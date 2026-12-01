"""STATE-18: joint empirical outcome planning with certificate-gated actions."""
from math import exp
from collections import Counter
from fractions import Fraction as F
from time import perf_counter
from resource17 import (ACTIONS, STEP_TICKS, EPISODE_TICKS, STEP_MIX_ATTEMPTS,
                        Ledger, propose, features, decision as old_decision,
                        make, Mixture, Diagram, ResourceLimit, push, tv)


def category(reason):
    if reason is None: return 'ok'
    if 'rounding' in reason or 'error budget' in reason: return 'error'
    if 'node cap' in reason or 'allocation cap' in reason or 'retained cap' in reason: return 'capacity'
    if 'work cap' in reason or 'tick budget' in reason: return 'work'
    if 'conversion' in reason: return 'conversion'
    if 'mixture' in reason: return 'mixture'
    return 'other'


def compact(row, future=0):
    return [int(row['ok']),row['ticks'],row['mixture_attempts'],category(row['reason']),future]


def labels(a,es,remaining):
    """Full action outcomes plus two-event fixed-high continuation, offline only."""
    result=[]
    for action in ACTIONS:
        l=Ledger(min(STEP_TICKS,remaining)); b,row=propose(a,es[0],action,l)
        future=0; left=remaining-l.used
        if b is not None:
            for e in es[1:3]:
                b,l2,_=old_decision(b,e,'fixed_high',left);left-=l2.used
                if b is None: break
                future+=1
        result.append(compact(row,future))
    return result


def neighbors(dataset,x,known=(),k=16):
    """Local empirical joint model. Failure conditioning is soft, never a proof."""
    def distance(z):
        return sum(((a-b)/max(1.,abs(a),abs(b)))**2 for a,b in zip(x,z))
    near=sorted(enumerate(dataset),key=lambda iz:(distance(iz[1]['x']),iz[0]))[:k]
    scenarios=[]
    for _,z in near:
        w=exp(-2*distance(z['x']))
        for j,row in known:
            y=z['actions'][j]; reason=category(row['reason'])
            if y[0]: w*=.06
            elif y[3]!=reason: w*=.35
            w*=1/(1+abs(row['ticks']-y[1])/12000)
        scenarios.append((w,z['actions']))
    total=sum(w for w,_ in scenarios)
    if not total: raise ValueError('empty outcome model')
    return [(w/total,y) for w,y in scenarios]


def plan(scenarios,actions,dd_budget,mix_budget,horizon,episode_remaining,
         future=True,depth=3):
    """Enumerate prefixes up to depth on an empirical joint law.

    Re-estimate after actual failures. Costs debit per scenario, even on
    failure. A clipped action is modeled as failed, not a full-budget success.
    Empty plan is an admissible stop decision. Prices are heuristic.
    """
    price=.25/max(20000.,min(STEP_TICKS,episode_remaining/(1+.1*horizon)))
    best=(0.,())
    initial=[(w,y,dd_budget,mix_budget) for w,y in scenarios]
    def visit(prefix,left,paths,value):
        nonlocal best
        if prefix and value>best[0]+1e-12: best=value,prefix
        if len(prefix)>=depth or not paths: return
        for j in left:
            if ACTIONS[j]!='mixture' and not any(b>0 for _,_,b,_ in paths):continue
            gain=0.;survivors=[]
            for w,y,b,m in paths:
                ok,t,u,reason,f=y[j]
                if ACTIONS[j]!='mixture' and b<=0:
                    survivors.append((w,y,b,m));continue
                used=min(t,b);mu=min(u,m)
                success=bool(ok and t<=b and u<=m)
                gain-=w*price*(used+250*mu)
                if success: gain+=w*(1+(.2*min(f,max(0,horizon-1)) if future else 0))
                else: survivors.append((w,y,b-used,m-mu))
            visit(prefix+(j,),tuple(i for i in left if i!=j),survivors,value+gain)
    visit((),tuple(actions),initial,0.)
    return best


def decide(a,e,remaining,horizon,dataset,policy):
    ledger=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];known=[];left=list(range(len(ACTIONS)))
    if isinstance(a,Mixture):
        j=ACTIONS.index('mixture');b,row=propose(a,e,'mixture',ledger);rows.append(row);left.remove(j)
        if b is not None:return b,ledger,rows,'committed'
        known.append((j,row))
    x=features(a,e,remaining)
    while left:
        left=[j for j in left if ACTIONS[j]=='mixture' or ledger.remaining()>0]
        if not left: break
        model=neighbors(dataset,x,known if policy!='voc_unconditioned' else ())
        val,seq=plan(model,left,ledger.remaining(),STEP_MIX_ATTEMPTS-ledger.mixture_attempts,horizon,remaining-ledger.used,
                     future=policy!='voc_myopic')
        if not seq:return None,ledger,rows,'predicted_stop'
        j=seq[0];b,row=propose(a,e,ACTIONS[j],ledger);row['predicted_plan']=list(seq);row['value']=val;rows.append(row);left.remove(j)
        if b is not None:return b,ledger,rows,'committed'
        known.append((j,row))
    return None,ledger,rows,'exhausted'


def run(n,events,policy,dataset,tree=None,episode_ticks=EPISODE_TICKS,audit_cap=4096,checkpoint=None):
    a=make(n);p={a.full:F(1)};ref=True;ticks=failed_ticks=mix=audits=missing=attempts=0;err=F(0);bound=F(0);seconds=0.;trace=[];stops=Counter()
    def snapshot():
        return dict(completed=a.turn,total=len(events),ticks=ticks,failed_ticks=failed_ticks,mixture_attempts=mix,
                    attempts=attempts,audits=audits,missing=missing,max_tv=float(err),max_bound=float(bound),seconds=seconds,trace=trace,stops=dict(stops))
    for i,e in enumerate(events):
        t=perf_counter()
        if policy.startswith('voc_'):b,l,rows,status=decide(a,e,episode_ticks-ticks,len(events)-i,dataset,policy)
        else:
            b,l,rows=old_decision(a,e,policy,episode_ticks-ticks,tree);status='committed' if b is not None else 'exhausted'
        seconds+=perf_counter()-t;ticks+=l.used;mix+=l.mixture_attempts;attempts+=l.attempts;failed_ticks+=sum(r['ticks'] for r in rows if not r['ok'])
        assert ticks<=episode_ticks and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS
        trace.append(dict(turn=i+1,status=status,ticks=l.used,attempts=rows))
        if b is None:
            stops[status]+=1
            if checkpoint:checkpoint(snapshot())
            break
        a=b;bound=max(bound,a.bound)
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
