"""STATE-17: learned resource allocation with a shared counted DD-work ledger.
Single-threaded stdlib inference. The ledger counts Manager.tick invocations,
including work in failed proposals; it is not a CPU time or RSS limit.
"""
from __future__ import annotations
from collections import Counter
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from fractions import Fraction as F
from math import log2
from time import perf_counter
from weighted_dd import Diagram, Manager, ResourceLimit
from hybrid16 import to_diagram, to_mixture, block_order
from ordering16 import cluster_step
from mixture import Mixture, Event, OPS
from routing import make, attempt
from hybrid import push, tv

# Each tier: retained nodes, per-manager allocations, per-manager ticks,
# per-attempt total ticks, maximum adjacent swaps.
TIERS={'L':(512,4096,12000,12000,0),
       'M':(1024,16000,50000,40000,32),
       'H':(2048,32000,100000,80000,64)}
ACTIONS=('L/direct','M/direct','M/cluster','H/direct','H/cluster','mixture')
STEP_TICKS=120000
EPISODE_TICKS=1500000
STEP_MIX_ATTEMPTS=6

class MeterStop(ResourceLimit): pass

@dataclass
class Ledger:
    limit: int
    used: int=0
    attempts: int=0
    mixture_attempts: int=0
    def remaining(self):return self.limit-self.used

@contextmanager
def metered(ledger,limit):
    """Process-local instrumentation; do not nest or run in parallel threads."""
    original=Manager.tick; start=ledger.used
    def tick(manager):
        if ledger.used>=ledger.limit or ledger.used-start>=limit:
            raise MeterStop('shared DD tick budget')
        ledger.used+=1
        return original(manager)
    Manager.tick=tick
    try:yield
    finally:Manager.tick=original


def mix_route(a,e,ledger):
    try:b=to_mixture(a) if isinstance(a,Diagram) else a
    except ResourceLimit:return None,'conversion'
    for route in ('adaptive','hybrid','branch'):
        if ledger.mixture_attempts>=STEP_MIX_ATTEMPTS:return None,'mixture attempt cap'
        ledger.mixture_attempts+=1
        result,_=attempt(b,e,route)
        if result is not None:return result,'mixture:'+route
    return None,'mixture routes'


def propose(a,e,action,ledger):
    """No mutation of the caller's state; failed attempts still debit work."""
    ledger.attempts+=1; before=ledger.used; mb=ledger.mixture_attempts
    why=None;b=None
    if action=='mixture':b,why=mix_route(a,e,ledger)
    else:
        tier,order=action.split('/');nodes,alloc,work,ticks,swaps=TIERS[tier]
        try:
            with metered(ledger,min(ticks,ledger.remaining())):
                if isinstance(a,Mixture):
                    # Compile in the current correlation-grouped order, without
                    # a separate unmetered natural-order retry.
                    d=to_diagram(a,block_order(a),nodes,alloc,work)
                else:
                    d=copy(a);d.node_cap=nodes;d.alloc_cap=alloc;d.work_cap=work
                if order=='cluster':b,_,_,_=cluster_step(d,e,max_swaps=swaps)
                else:b=copy(d);b.step(e)
                # No-op updates on a previously larger DD must still fit tier.
                if b.nodes()>nodes:raise ResourceLimit('post-update retained cap')
        except ResourceLimit as ex:b=None;why=str(ex)
    if b is not None:
        assert b.turn==a.turn+1 and b.bound<=b.budget
    return b,dict(action=action,ok=b is not None,ticks=ledger.used-before,mixture_attempts=ledger.mixture_attempts-mb,reason=None if b is not None else why)


def features(a,e,remaining):
    n=a.width;is_dd=isinstance(a,Diagram)
    atoms=a.supports() if is_dd else a.support_upper()
    cells=a.nodes() if is_dd else a.cells()
    if is_dd:
        largest=0;parts=0;anchor=0.;cap=a.node_cap
    else:
        largest=max(len(f.p) for _,b in a.parts for f in b.factors);parts=len(a.parts);cap=a.cell_cap
        anchor=float(sum(w for w,b in a.parts if b.guaranteed()&e.mask))
    return [float(is_dd),n/64,cells/n,cells/cap,log2(max(1,atoms))/n,parts/24,largest/64,
            anchor,float(a.bound/a.budget),remaining/EPISODE_TICKS,e.mask.bit_count()/n,
            float(e.rate),*[float(e.op==o) for o in OPS]]


def predict(tree,x):
    i=0
    while tree['left'][i]!=-1:
        i=tree['left'][i] if x[tree['feature'][i]]<=tree['threshold'][i] else tree['right'][i]
    return tree['value'][i]


def ranked(a,e,policy,remaining,tree=None):
    if policy=='learned':
        x=features(a,e,remaining);scores=predict(tree,x)
        return sorted(ACTIONS,key=lambda k:(scores[ACTIONS.index(k)],ACTIONS.index(k)))
    if policy=='escalate':return ['L/direct','M/direct','M/cluster','H/direct','H/cluster','mixture']
    if policy=='high_first':return ['H/direct','H/cluster','mixture','M/direct','M/cluster','L/direct']
    if policy=='medium_first':return ['M/direct','M/cluster','H/direct','H/cluster','mixture','L/direct']
    if policy=='fixed_medium':return ['M/cluster','mixture']
    if policy=='fixed_high':return ['H/cluster','mixture']
    raise ValueError(policy)


def decision(a,e,policy,remaining,tree=None):
    ledger=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[]
    # Identical cheap mixture-first prefix across arms; avoid duplicate attempts.
    if isinstance(a,Mixture):
        b,row=propose(a,e,'mixture',ledger);rows.append(row)
        if b is not None:return b,ledger,rows
    for action in ranked(a,e,policy,remaining,tree):
        if action=='mixture' and isinstance(a,Mixture):continue
        if action!='mixture' and not ledger.remaining():continue
        b,row=propose(a,e,action,ledger);rows.append(row)
        if b is not None:return b,ledger,rows
    return None,ledger,rows


def teacher(a,e,remaining):
    """One-event offline labels from independent proposals. No future events.
    Successful score prices counted DD ticks and retained representation cells.
    Failure receives a large penalty. Labels are not an online planner budget.
    """
    costs=[];receipts=[]
    for action in ACTIONS:
        l=Ledger(min(STEP_TICKS,max(0,remaining)))
        b,r=propose(a,e,action,l);receipts.append(r)
        size=(b.nodes() if isinstance(b,Diagram) else b.cells()) if b is not None else 0
        costs.append((r['ticks']+4*size+250*r['mixture_attempts']) if b is not None else 1e6+r['ticks'])
    return costs,receipts


def run(n,events,policy,tree=None,episode_ticks=EPISODE_TICKS,audit=True,checkpoint=None,audit_cap=8192):
    a=make(n);p={a.full:F(1)};ref=True;ticks=failed_ticks=mix=attempts=failed=0;audits=missing=0;err=F(0);max_bound=F(0);routes=Counter();trace=[];seconds=0.;peak=0
    def snapshot():
        return dict(completed=a.turn,total=len(events),ticks=ticks,failed_ticks=failed_ticks,mixture_attempts=mix,attempts=attempts,failed_attempts=failed,audits=audits,missing=missing,max_tv=float(err),max_bound=float(max_bound),seconds=seconds,peak_cells_or_nodes=peak,routes=dict(routes),trace=trace)
    for i,e in enumerate(events):
        t=perf_counter();b,l,rows=decision(a,e,policy,episode_ticks-ticks,tree);seconds+=perf_counter()-t
        ticks+=l.used;mix+=l.mixture_attempts;attempts+=l.attempts;failed+=sum(not r['ok'] for r in rows);failed_ticks+=sum(r['ticks'] for r in rows if not r['ok'])
        assert ticks<=episode_ticks and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS
        trace.append(dict(turn=i+1,ticks=l.used,attempts=rows,committed=b is not None))
        if b is None:
            if checkpoint:checkpoint(snapshot())
            break
        a=b;routes[rows[-1]['action']]+=1;max_bound=max(max_bound,a.bound);peak=max(peak,a.nodes() if isinstance(a,Diagram) else a.cells())
        if audit:
            if ref:
                q=push(p,e,a.full)
                if len(q)>audit_cap:ref=False
                else:p=q
            if ref:
                try:q=a.explicit(audit_cap)
                except ResourceLimit:missing+=1
                else:
                    d=tv(p,q);assert d<=a.bound<=a.budget;audits+=1;err=max(err,d)
            else:missing+=1
        if checkpoint:checkpoint(snapshot())
    return snapshot()
