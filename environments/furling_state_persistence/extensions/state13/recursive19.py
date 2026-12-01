"""STATE-19: longer continuation values and tied iterative action scoring."""
from fractions import Fraction as F
from time import perf_counter
import math
from resource17 import (ACTIONS, STEP_TICKS, EPISODE_TICKS, STEP_MIX_ATTEMPTS, Ledger, propose, features, decision as old_decision, make, Mixture, Diagram, ResourceLimit, push, tv)
from voc18 import decide as voc_decide
HORIZON=8
REFINEMENT_CAP=512
GAMMA=.97
PRICE=.25/STEP_TICKS

def utility(done,ticks,mix):
    return float(done)-PRICE*(ticks+250*mix)

def rollout_labels(a,events,remaining):
    """Individual first action, then fixed-high for up to seven future events."""
    assert 1<=len(events)<=HORIZON
    out=[]
    for action in ACTIONS:
        l=Ledger(min(STEP_TICKS,max(0,remaining)));b,row=propose(a,events[0],action,l)
        steps=[dict(ok=int(b is not None),ticks=l.used,mix=l.mixture_attempts)];balance=remaining-l.used
        for e in events[1:]:
            if b is None:steps.append(dict(ok=0,ticks=0,mix=0));continue
            b,l,_=old_decision(b,e,'fixed_high',balance);balance-=l.used
            steps.append(dict(ok=int(b is not None),ticks=l.used,mix=l.mixture_attempts))
        q=[];v=0.
        for i,s in enumerate(steps):
            v+=GAMMA**i*utility(s['ok'],s['ticks'],s['mix']);q.append(v)
        out.append(dict(action=action,steps=steps,q=q))
    return out

def norm_features(x):
    z=list(x)
    for i in (2,3,6):z[i]=math.log1p(max(0,z[i]))
    return [max(-4.,min(4.,v)) for v in z]

def infer(net,x,depth,horizon=8):
    def affine(w,b,v):return [bi+sum(a*t for a,t in zip(row,v)) for row,bi in zip(w,b)]
    def tanh(v):return [math.tanh(t) for t in v]
    h=tanh(affine(net['inp.weight'],net['inp.bias'],norm_features(x)+[min(HORIZON,horizon)/HORIZON]))
    for _ in range(depth):
        z=tanh(affine(net['block.weight'],net['block.bias'],h));h=[a+.5*b for a,b in zip(h,z)]
    return affine(net['out.weight'],net['out.bias'],h)

def decide(a,e,remaining,horizon,net,depth,refinements):
    ledger=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];left=list(range(len(ACTIONS)))
    if isinstance(a,Mixture):
        j=ACTIONS.index('mixture');b,row=propose(a,e,'mixture',ledger);rows.append(row);left.remove(j)
        if b is not None:return b,ledger,rows,0
    d=min(depth,refinements)
    if d:
        q=infer(net,features(a,e,remaining),d,horizon);left.sort(key=lambda j:(-q[j],j))
    else:
        order=['H/direct','H/cluster','mixture','M/direct','M/cluster','L/direct'];left.sort(key=lambda j:order.index(ACTIONS[j]))
    for j in left:
        if ACTIONS[j]!='mixture' and not ledger.remaining():continue
        b,row=propose(a,e,ACTIONS[j],ledger);rows.append(row)
        if b is not None:return b,ledger,rows,d
    return None,ledger,rows,d

def run(n,events,policy,models,model18,tree17,checkpoint=None):
    a=make(n);p={a.full:F(1)};ref=True;ticks=failed=mix=audits=missing=attempts=refinements=0
    err=bound=F(0);seconds=0.;trace=[];reason='complete'
    def snapshot():
        return dict(completed=a.turn,total=len(events),ticks=ticks,failed_ticks=failed,mixture_attempts=mix,attempts=attempts,refinements=refinements,audits=audits,missing=missing,max_tv=float(err),max_bound=float(bound),seconds=seconds,reason=reason,trace=trace)
    for i,e in enumerate(events):
        rem=EPISODE_TICKS-ticks;t=perf_counter();d=0
        if policy=='voc_joint':b,l,rs,status=voc_decide(a,e,rem,len(events)-i,model18,'voc_joint')
        elif policy in ('fixed_high','high_first'):
            b,l,rs=old_decision(a,e,policy,rem,tree17);status='committed' if b is not None else 'exhausted'
        else:
            name,depth=policy.rsplit('_',1);b,l,rs,d=decide(a,e,rem,len(events)-i,models[name],int(depth),REFINEMENT_CAP-refinements);status='committed' if b is not None else 'exhausted'
        seconds+=perf_counter()-t;ticks+=l.used;mix+=l.mixture_attempts;attempts+=l.attempts;refinements+=d;failed+=sum(r['ticks'] for r in rs if not r['ok'])
        assert ticks<=EPISODE_TICKS and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS and refinements<=REFINEMENT_CAP
        trace.append(dict(turn=i+1,status=status,ticks=l.used,refinements=d,attempts=rs))
        if b is None:
            reason=status
            if checkpoint:checkpoint(snapshot())
            break
        a=b;bound=max(bound,a.bound)
        if ref:
            q=push(p,e,a.full)
            if len(q)>4096:ref=False
            else:p=q
        if ref:
            try:q=a.explicit(4096)
            except ResourceLimit:missing+=1
            else:
                z=tv(p,q);assert z<=a.bound<=a.budget;audits+=1;err=max(err,z)
        else:missing+=1
        if checkpoint:checkpoint(snapshot())
    return snapshot()
