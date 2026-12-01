"""Exact reordering and bounded online correlation clustering."""
from copy import copy
from weighted_dd import Diagram, Manager, ResourceLimit


def clustered_order(order,mask):
    affected=[x for x in order if not mask&(1<<x)]
    if not 2<=len(affected)<=4:return tuple(order)
    at=order.index(affected[0]); rest=[x for x in order if x not in affected]
    return tuple(rest[:at]+affected+rest[at:])


def reorder(a,target,max_swaps=96):
    """Exact transaction; cap adjacent swaps and all intermediate retained nodes."""
    if len(target)!=len(a.m.order) or set(target)!=set(a.m.order):raise ValueError('target order')
    cur=list(a.m.order);moves=[]
    for i,bit in enumerate(target):
        j=cur.index(bit)
        while j>i:
            moves.append(j-1);cur[j-1],cur[j]=cur[j],cur[j-1];j-=1
    if len(moves)>max_swaps:raise ResourceLimit('reorder swap cap')
    m,r=a.m,a.root
    for j in moves:
        m,r=m.swap(r,j,a.alloc_cap,a.work_cap)
        if len(m.reachable(r))>a.node_cap:raise ResourceLimit('reorder intermediate cap')
    dst=Manager(m.order,a.alloc_cap,a.work_cap);root=dst.copy_from(m,r)
    b=copy(a);b.m,b.root=dst,root
    return b,len(moves)


def cluster_step(a,e,max_swaps=96):
    """Try grouping current co-removed bits, then unchanged order. No future inputs."""
    target=clustered_order(a.m.order,e.mask) if e.op=='intersect' and 0<e.rate<1 else a.m.order
    if target!=a.m.order:
        try:
            b,swaps=reorder(a,target,max_swaps);r=b.step(e)
            return b,r,swaps,'cluster'
        except ResourceLimit:pass
    b=copy(a);r=b.step(e);return b,r,0,'unchanged'
