"""STATE-20: incremental refinement, learned exit and recall of earlier ranking."""
from math import tanh
from random import Random
from fractions import Fraction as F
from time import perf_counter
from recursive19 import norm_features
from resource17 import (ACTIONS,STEP_TICKS,EPISODE_TICKS,STEP_MIX_ATTEMPTS,Ledger,propose,features,decision as old_decision,make,Mixture,ResourceLimit,push,tv)
from voc18 import decide as voc_decide
PRICE=.003
MAX_DEPTH=4
REFINEMENT_CAP=512

def affine(w,b,v):return [bi+sum(a*t for a,t in zip(row,v)) for row,bi in zip(w,b)]

def encode(net,x,horizon):return [tanh(t) for t in affine(net['inp.weight'],net['inp.bias'],norm_features(x)+[min(8,horizon)/8])]

def refine(net,h):
    z=affine(net['block.weight'],net['block.bias'],h); h=[a+.5*tanh(b) for a,b in zip(h,z)]
    return h,affine(net['out.weight'],net['out.bias'],h)

def rank(q,eligible):return sorted(eligible,key=lambda j:(-q[j],j))

def gate_features(x,horizon,eligible,scores):
    # All features depend only on observed prefix of refinement passes.
    f=norm_features(x)+[min(8,horizon)/8]+[float(j in eligible) for j in range(6)]
    for q in scores:
        r=rank(q,eligible); f+=q+[q[r[0]]-q[r[1]] if len(r)>1 else 0.]
    return f

def predicted(model,f):
    z=[(a-b)/c for a,b,c in zip(f,model['mean'],model['scale'])]
    return affine(model['coef'],model['bias'],z)

def choose(gates,mode,x,horizon,eligible,scores,limit=4):
    d=len(scores); model=gates[mode][str(d)]
    options=model['options']; values=predicted(model,gate_features(x,horizon,eligible,scores)) if options else []
    choices=[(0.,d)]+[(v,int(k)) for k,v in zip(options,values) if int(k)!=0 or d<limit]
    # 0 = continue; d = current exit. Prefer current on exact ties.
    return max(choices,key=lambda z:(z[0],z[1]==d,z[1]))[1]

def decide_rank(net,gates,policy,x,horizon,eligible,limit,rng=None):
    if limit<1: return [j for k in ('H/direct','H/cluster','mixture','M/direct','M/cluster','L/direct') for j in eligible if ACTIONS[j]==k],0,0
    if policy.startswith('fixed_'): target=min(limit,int(policy[-1]))
    elif policy=='random_matched':
        u=rng.random(); total=0.;target=4
        for d,p in enumerate(gates['random_depth_probs'],1):
            total+=p
            if u<total:target=d;break
        target=min(limit,target)
    else:target=limit
    h=encode(net,x,horizon);scores=[]
    for d in range(1,target+1):
        h,q=refine(net,h);scores.append(q)
        if policy in ('early','recall'):
            j=choose(gates,policy,x,horizon,eligible,scores,target)
            if j:return rank(scores[j-1],eligible),d,j
    return rank(scores[-1],eligible),len(scores),len(scores)

def decide(a,e,remaining,horizon,net,gates,policy,passes_left,rng):
    l=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];eligible=list(range(6))
    if isinstance(a,Mixture):
        j=ACTIONS.index('mixture');b,r=propose(a,e,'mixture',l);rows.append(r);eligible.remove(j)
        if b is not None:return b,l,rows,0,0
    eligible=[j for j in eligible if ACTIONS[j]=='mixture' or l.remaining()>0]
    if not eligible:return None,l,rows,0,0
    ordered,d,j=decide_rank(net,gates,policy,features(a,e,remaining),horizon,eligible,min(4,passes_left),rng)
    for k in ordered:
        if ACTIONS[k]!='mixture' and not l.remaining():continue
        b,r=propose(a,e,ACTIONS[k],l);rows.append(r)
        if b is not None:return b,l,rows,d,j
    return None,l,rows,d,j

def run(n,events,policy,net,gates,model18,tree17,seed,checkpoint=None):
    a=make(n);p={a.full:F(1)};ref=True;ticks=failed=mix=audits=missing=attempts=passes=hard=recalls=0;err=bound=F(0);seconds=0.;trace=[];rng=Random(seed);hist=[0]*5
    def snapshot():return dict(completed=a.turn,total=len(events),ticks=ticks,failed_ticks=failed,mixture_attempts=mix,attempts=attempts,passes=passes,hard_decisions=hard,recalls=recalls,depth_hist=hist,audits=audits,missing=missing,max_tv=float(err),max_bound=float(bound),seconds=seconds,trace=trace)
    for i,e in enumerate(events):
        rem=EPISODE_TICKS-ticks;t=perf_counter();d=j=0
        if policy=='voc_joint':b,l,rs,_=voc_decide(a,e,rem,len(events)-i,model18,'voc_joint')
        elif policy=='fixed_high':b,l,rs=old_decision(a,e,policy,rem,tree17)
        else:b,l,rs,d,j=decide(a,e,rem,len(events)-i,net,gates,policy,REFINEMENT_CAP-passes,rng)
        seconds+=perf_counter()-t;ticks+=l.used;mix+=l.mixture_attempts;attempts+=l.attempts;passes+=d;hard+=bool(d);recalls+=bool(d and j<d);hist[d]+=1;failed+=sum(r['ticks'] for r in rs if not r['ok'])
        assert ticks<=EPISODE_TICKS and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS and passes<=REFINEMENT_CAP
        trace.append(dict(turn=i+1,committed=b is not None,ticks=l.used,passes=d,exit=j,attempts=rs))
        if b is None:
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
