"""Exact mixture/DD conversion and certificate-preserving fallback controller."""
from functools import lru_cache
from fractions import Fraction as F
from collections import defaultdict
from weighted_dd import Diagram, Manager, ResourceLimit
from mixture import Mixture, Blocks, Block, canonical, valid
from routing import attempt
from ordering16 import cluster_step


def product_root(m,b):
    owners={i:j for j,f in enumerate(b.factors) for i in m.order if f.mask&(1<<i)}
    init=tuple(tuple(sorted(f.p.items())) for f in b.factors)
    @lru_cache(None)
    def rec(l,state):
        m.tick()
        if l==m.n:return 1
        bit=1<<m.order[l];j=owners[m.order[l]];branches=[]
        for value in (0,1):
            items=tuple((s&~bit,w) for s,w in state[j] if bool(s&bit)==value);total=sum((w for _,w in items),F(0))
            if total:
                conditional=tuple(sorted((s,w/total) for s,w in items));nxt=state[:j]+(conditional,)+state[j+1:];branches.append((total,rec(l+1,nxt)))
            else:branches.append((F(0),0))
        assert sum(w for w,_ in branches)==1
        return m.mk(l,branches[1][0],branches[0][1],branches[1][1])
    return rec(0,init)


def block_order(a):
    # Choose the component with the greatest explicit within-block correlation
    # proxy (number of bits in non-singleton blocks). Group its variables.
    _,b=max(a.parts,key=lambda wb:(sum(f.mask.bit_count() for f in wb[1].factors if f.mask.bit_count()>1),wb[0]))
    return tuple(i for f in b.factors for i in range(a.width) if f.mask&(1<<i))


def to_diagram(a,order=None,node_cap=1024,alloc_cap=16000,work_cap=50000):
    order=block_order(a) if order is None else tuple(order)
    m=Manager(order,alloc_cap,work_cap);mix,_=m.operators();weight=F(0);root=0
    for w,b in a.parts:
        r=product_root(m,b);root=mix(root,r,w/(weight+w));weight+=w
    assert weight==1
    if len(m.reachable(root))>node_cap:raise ResourceLimit('mixture-to-DD retained node cap')
    d=Diagram(a.width,a.budget,node_cap,alloc_cap,work_cap,order=order)
    dst=Manager(order,alloc_cap,work_cap);d.root=dst.copy_from(m,root);d.m=dst;d.bound=a.bound;d.turn=a.turn;d.mixture_caps=(a.cap,a.cell_cap,a.merge_cap)
    return d


def to_mixture(a,cap=None,cell_cap=None,merge_cap=None):
    defaults=getattr(a,"mixture_caps",(24,32*a.width,64))
    cap=defaults[0] if cap is None else cap;cell_cap=defaults[1] if cell_cap is None else cell_cap;merge_cap=defaults[2] if merge_cap is None else merge_cap
    if a.supports()>cell_cap:raise ResourceLimit('DD-to-mixture enumeration cap')
    p=a.explicit(cell_cap);b=canonical(Blocks(a.width,(Block(a.full,p),)));valid(b)
    if b.cells()>cell_cap:raise ResourceLimit('DD-to-mixture cell cap')
    out=Mixture(a.width,a.budget,components=cap,cells=cell_cap,merge_cap=merge_cap,route='adaptive');out.parts=[(F(1),b)];out.bound=a.bound;out.turn=a.turn
    return out


def step(a,e,node_cap=1024):
    """Mixture preferred; exact conversion only after the available routes fail."""
    if isinstance(a,Mixture):
        for route in ('adaptive','hybrid','branch'):
            b,_=attempt(a,e,route)
            if b is not None:return b,'mixture:'+route
        for order in (block_order(a),tuple(range(a.width))):
            try:
                d=to_diagram(a,order,node_cap);b,_,_,_=cluster_step(d,e)
                return b,'mixture->DD'
            except ResourceLimit:pass
        raise ResourceLimit('mixture routes and DD conversion/update rejected')
    try:b,_,_,_=cluster_step(a,e);return b,'DD'
    except ResourceLimit:pass
    m=to_mixture(a)
    for route in ('adaptive','hybrid','branch'):
        b,_=attempt(m,e,route)
        if b is not None:return b,'DD->mixture:'+route
    raise ResourceLimit('DD and mixture routes rejected')
