"""Exact rational hybrid block/sparse predictive memory, STATE-13."""
from __future__ import annotations
from collections import defaultdict
from dataclasses import dataclass
from fractions import Fraction as F
from functools import reduce
from heapq import heappop, heappush
from math import prod

OPS = ('replace', 'intersect', 'reset')

class ResourceLimit(RuntimeError):
    pass

@dataclass(frozen=True)
class Event:
    op: str
    mask: int
    rate: F

    def validate(self, full):
        if self.op not in OPS or type(self.mask) is not int or not 1 <= self.mask <= full or not isinstance(self.rate, F) or not 0 <= self.rate <= 1:
            raise ValueError('invalid event')


def target(s, e, full):
    return e.mask if e.op == 'replace' else full if e.op == 'reset' else (s & e.mask) or s


def push(p, e, full):
    out = defaultdict(F)
    for s, w in p.items():
        out[s] += w*(1-e.rate)
        out[target(s,e,full)] += w*e.rate
    return {s:w for s,w in out.items() if w}


def tv(p,q):
    return sum((abs(p.get(s,0)-q.get(s,0)) for s in p.keys()|q.keys()), F(0))/2


def role_report(p,n):
    out=[F(0)]*n
    for s,w in p.items():
        a=w/s.bit_count()
        while s:
            b=s&-s; out[b.bit_length()-1]+=a; s^=b
    return out


def conv(a,b):
    out=[F(0)]*(len(a)+len(b)-1)
    for i,x in enumerate(a):
        if x:
            for j,y in enumerate(b):
                if y: out[i+j]+=x*y
    return out


@dataclass(frozen=True)
class Block:
    mask: int
    p: dict[int,F]


@dataclass(frozen=True)
class Blocks:
    """Product of disjoint blocks over all n bits. Fixed bits are one-cell blocks."""
    width: int
    factors: tuple[Block,...]

    @classmethod
    def point(cls,n,s):
        return cls(n,tuple(Block(1<<i,{s&(1<<i):F(1)}) for i in range(n)))

    @property
    def full(self): return (1<<self.width)-1

    def validate(self):
        union=0; guaranteed=0
        for b in self.factors:
            assert b.mask and not (union&b.mask)
            union|=b.mask
            assert b.p and all(0<=s<=self.full and s&~b.mask==0 and w>0 for s,w in b.p.items()) and sum(b.p.values())==1
            common=reduce(int.__and__,b.p)
            guaranteed|=common
        assert union==self.full and guaranteed

    def guaranteed(self):
        return reduce(int.__or__,(reduce(int.__and__,b.p) for b in self.factors),0)

    def support_count(self): return prod(len(b.p) for b in self.factors)
    def cells(self): return sum(len(b.p) for b in self.factors)

    def top(self, cap, tail_budget):
        """Exact largest-mass Cartesian products, without full enumeration.

        Every child has mass <= its parent. Heap stores frontier, seen prevents
        duplicate index vectors. Distinct tuples represent distinct support masks.
        """
        if cap<1 or not 0<=tail_budget<=1: raise ValueError('top arguments')
        fixed=0; lists=[]
        for b in self.factors:
            if len(b.p)==1: fixed|=next(iter(b.p))
            else: lists.append(sorted(b.p.items(),key=lambda kv:(-kv[1],kv[0])))
        if not lists: return {fixed:F(1)},F(0),1
        start=(0,)*len(lists)
        heap=[(-prod(v[0][1] for v in lists),start)]; seen={start}; out={}; total=F(0)
        while heap and len(out)<cap:
            neg,ix=heappop(heap); w=-neg; s=fixed
            for a,j in zip(lists,ix): s|=a[j][0]
            assert s not in out and s
            out[s]=w; total+=w
            if 1-total<=tail_budget: return {s:w/total for s,w in out.items()},1-total,len(seen)
            for d,j in enumerate(ix):
                if j+1<len(lists[d]):
                    nxt=ix[:d]+(j+1,)+ix[d+1:]
                    if nxt not in seen:
                        seen.add(nxt); heappush(heap,(-w*lists[d][j+1][1]/lists[d][j][1],nxt))
        raise ResourceLimit('top-k conversion cannot certify tail budget')

    def exact(self,cap):
        if self.support_count()>cap: raise ResourceLimit('explicit enumeration cap')
        return self.top(cap,F(0))[0]

    def apply_intersect(self,e,merge_cap):
        # A surviving guaranteed bit eliminates empty-intersection fallback.
        if not (self.guaranteed()&e.mask): raise ResourceLimit('no guaranteed surviving bit')
        if e.rate==0: return self
        affected=[b for b in self.factors if any(s&~e.mask for s in b.p)]
        if not affected: return self
        if e.rate==1:
            factors=[]
            for b in self.factors:
                out=defaultdict(F)
                for s,w in b.p.items(): out[s&e.mask]+=w
                factors.append(Block(b.mask,dict(out)))
            return Blocks(self.width,tuple(factors)).split_constants()
        if prod(len(b.p) for b in affected)>merge_cap: raise ResourceLimit('joint block expansion cap')
        joint={0:F(1)}; mask=0
        for b in affected:
            joint={s|t:w*v for s,w in joint.items() for t,v in b.p.items()}; mask|=b.mask
        # The *same* acceptance coin is applied to every affected block.
        out=defaultdict(F)
        for s,w in joint.items():
            out[s]+=w*(1-e.rate); out[s&e.mask]+=w*e.rate
        if len(out)>merge_cap: raise ResourceLimit('joint block output cap')
        factors=[b for b in self.factors if not b.mask&mask]+[Block(mask,dict(out))]
        return Blocks(self.width,tuple(factors)).split_constants()

    def split_constants(self):
        factors=[]
        for b in self.factors:
            common=reduce(int.__and__,b.p); possible=reduce(int.__or__,b.p)
            variable=possible^common; const=b.mask^variable
            while const:
                bit=const&-const; factors.append(Block(bit,{bit&common:F(1)})); const^=bit
            if variable: factors.append(Block(variable,{s&variable:w for s,w in b.p.items()}))
        return Blocks(self.width,tuple(sorted(factors,key=lambda b:b.mask)))

    def report(self):
        # Outside-block cardinality distribution is independent of the block.
        # For each local bit, integrate its indicator / total cardinality.
        sizes=[]
        for b in self.factors:
            v=[F(0)]*(b.mask.bit_count()+1)
            for s,w in b.p.items(): v[s.bit_count()]+=w
            sizes.append(v)
        prefix=[[F(1)]]
        for v in sizes: prefix.append(conv(prefix[-1],v))
        suffix=[[F(1)] for _ in range(len(sizes)+1)]
        for i in reversed(range(len(sizes))): suffix[i]=conv(sizes[i],suffix[i+1])
        report=[F(0)]*self.width
        for i,b in enumerate(self.factors):
            other=conv(prefix[i],suffix[i+1]); coeff={k:sum((w/F(k+j) for j,w in enumerate(other) if w),F(0)) for k in {s.bit_count() for s in b.p if s}}
            for s,w in b.p.items():
                if s:
                    a=w*coeff[s.bit_count()]
                    while s:
                        bit=s&-s; report[bit.bit_length()-1]+=a; s^=bit
        assert sum(report)==1
        return report


def independent_blocks(p,n):
    """Exact sparse-to-product conversion if all coordinates independent.
    Needs a guaranteed bit; check cardinality and every positive atom.
    """
    marg=[sum((w for s,w in p.items() if s&(1<<i)),F(0)) for i in range(n)]
    if 1 not in marg or 1<<sum(0<x<1 for x in marg)!=len(p): return None
    for s,w in p.items():
        if w!=prod(x if s&(1<<i) else 1-x for i,x in enumerate(marg)): return None
    return Blocks(n,tuple(Block(1<<i,{s:w for s,w in ((0,1-x),(1<<i,x)) if w}) for i,x in enumerate(marg)))


def compress(p,cap,room):
    keep={}; total=F(0)
    for s,w in sorted(p.items(),key=lambda kv:(-kv[1],kv[0]))[:cap]:
        keep[s]=w; total+=w
        if 1-total<=room: return {s:w/total for s,w in keep.items()},1-total
    raise ResourceLimit('sparse capacity cannot meet certificate')


class Hybrid:
    """Block-first controller; exact merges, certified top-k fallback.

    Sparse cap limits retained atoms; merge cap limits joint block atoms.
    total block cap limits factor cells. No claims about process RSS.
    """
    def __init__(self,width,budget=F(1,100),sparse_cap=2048,merge_cap=256,block_cap=4096):
        if type(width) is not int or width<1 or not isinstance(budget,F) or not 0<=budget<=1 or any(type(v) is not int or v<1 for v in (sparse_cap,merge_cap,block_cap)) or block_cap<width:
            raise ValueError('configuration')
        self.width=width; self.full=(1<<width)-1; self.budget=budget
        self.sparse_cap=sparse_cap; self.merge_cap=merge_cap; self.block_cap=block_cap
        self.state=Blocks.point(width,self.full); self.bound=F(0); self.turn=0; self.routes={}

    def mode(self):
        if isinstance(self.state,dict): return 'sparse'
        return 'blocks' if any(b.mask.bit_count()>1 for b in self.state.factors) else 'independent'

    def report(self): return self.state.report() if isinstance(self.state,Blocks) else role_report(self.state,self.width)
    def cells(self): return self.state.cells() if isinstance(self.state,Blocks) else len(self.state)
    def support_count(self): return self.state.support_count() if isinstance(self.state,Blocks) else len(self.state)
    def exact_representation(self,cap=100000): return self.state.exact(cap) if isinstance(self.state,Blocks) else self.state.copy()

    def step(self,e):
        e.validate(self.full); prev=self.bound
        contraction=1-e.rate if e.op in ('replace','reset') else F(1)
        bound=prev*contraction; route='noop'; nxt=self.state
        if e.rate:
            if e.rate==1 and e.op in ('replace','reset'):
                nxt=Blocks.point(self.width,target(self.full,e,self.full)); route='certain_rebuild'
            else:
                if isinstance(self.state,Blocks) and e.op=='intersect':
                    try:
                        candidate=self.state.apply_intersect(e,self.merge_cap)
                        if candidate.cells()>self.block_cap: raise ResourceLimit('block total cap')
                        nxt=candidate; route='block_update'
                    except ResourceLimit:
                        route='fallback'
                else: route='fallback' if isinstance(self.state,Blocks) else 'sparse_update'
                if route in ('fallback','sparse_update'):
                    # Spend at most half the available slack on pre-conversion,
                    # reserving the remainder for after the transition. If a
                    # sparse input already exists, no conversion loss occurs.
                    if isinstance(self.state,Blocks):
                        slack=self.budget-bound
                        if contraction:
                            p,tail,_=self.state.top(self.sparse_cap, min(F(1),slack/(2*contraction)))
                        else:
                            p,tail,_=self.state.top(self.sparse_cap,F(1))
                        bound+=contraction*tail
                    else: p=self.state
                    p=push(p,e,self.full)
                    nxt,tail=compress(p,self.sparse_cap,self.budget-bound); bound+=tail
                    # Exact refactorization of the approximant, if independent.
                    # Limit the optional diagnostic cost on large sparse states.
                    if len(nxt)<=256:
                        product=independent_blocks(nxt,self.width)
                        if product is not None and product.cells()<=self.block_cap:
                            nxt=product; route+='->independent'
        if bound>self.budget: raise ResourceLimit('certificate exceeds budget')
        self.state=nxt; self.bound=bound; self.turn+=1
        self.routes[route]=self.routes.get(route,0)+1
        return route
