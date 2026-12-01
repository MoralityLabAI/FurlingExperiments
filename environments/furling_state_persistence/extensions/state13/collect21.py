"""Controlled hard-state gym: three policy-relative futures per first action."""
import argparse,json,random,time
from pathlib import Path
from fractions import Fraction as F
from resource17 import ACTIONS, Ledger, STEP_TICKS, propose, features, decision, Diagram, Event, ResourceLimit, push,tv
from recursive19 import GAMMA,utility
ROOT=Path(__file__).resolve().parent
SPLITS={'train':range(182000,182012),'validation':range(183000,183006),'test':range(184000,184008)}
WIDTHS=(12,16,24)
CHALLENGE_SPLITS={'train':range(185000,185012),'validation':range(186000,186006),'test':range(187000,187008)}
CHALLENGE_WIDTHS=(24,32)

def fixture(seed,width,challenge=False):
    rng=random.Random(seed*100+width); full=(1<<width)-1
    order=list(range(width)); rng.shuffle(order)
    if challenge:
        order=list(range(width)); rng.shuffle(order)
    a=Diagram(width,F(1,100),node_cap=2048,order=order)
    p={full:F(1)}; prefix=[]
    family=('pairs','overlap','mixed')[seed%3]
    bits=list(range(width-1));rng.shuffle(bits)
    for i in range((9+seed%3) if challenge else (4+seed%3)):
        if challenge:
            # Independent singleton writes build >512 implicit atoms, with
            # later correlated updates creating an order-sensitive challenge.
            selected=[bits[i]] if i<9 else rng.sample(bits,2)
        elif family=='pairs':
            j=(2*i)%len(bits); selected=[bits[j],bits[(j+1)%len(bits)]]
        else: selected=rng.sample(bits,1+rng.randrange(min(3,len(bits))))
        mask=full^sum(1<<j for j in selected);op='intersect'
        if not challenge and family=='mixed' and i==2:op='replace';mask=rng.randrange(1,full+1)
        e=Event(op,mask,F(rng.choice((1,2,3)),4))
        try:a.step(e)
        except ResourceLimit:break
        p=push(p,e,full);prefix.append(e)
        assert tv(p,a.explicit(8192))<=a.bound
    selected=rng.sample(bits,2+seed%2)
    e=Event('intersect' if seed%4 else 'replace',full^sum(1<<j for j in selected),F(rng.choice((1,2,3)),4))
    future=[]
    for variant in range(3):
        r=random.Random(seed*10000+width*10+variant);es=[]
        for t in range(3):
            if variant==0 and t==0:ev=Event('reset',full,F(1))
            elif variant==1:
                b=r.sample(bits,min(4,len(bits)));ev=Event('intersect',full^sum(1<<j for j in b),F(r.choice((1,2,3)),4))
            else:ev=Event(r.choice(('intersect','replace','reset')),r.randrange(1,full+1),F(r.randrange(1,5),4))
            es.append(ev)
        future.append(es)
    budget=(100,400,1000,3000,10000,24000)[seed%6] if challenge else (2500,8000,24000,120000)[seed%4]
    return a,p,prefix,e,future,budget,family

def label(seed,width,challenge=False):
    a,p,prefix,e,futures,budget,family=fixture(seed,width,challenge); rows=[];audit=0
    for j,action in enumerate(ACTIONS):
        ledger=Ledger(min(STEP_TICKS,budget)); b,r=propose(a,e,action,ledger)
        if b is not None:
            q=push(p,e,a.full);assert tv(q,b.explicit(8192))<=b.bound<=b.budget;audit+=1
        paths=[]
        for es in futures:
            state=b;balance=budget-ledger.used; steps=[dict(ok=int(b is not None),ticks=ledger.used,mix=ledger.mixture_attempts)]
            for event in es:
                if state is None:steps.append(dict(ok=0,ticks=0,mix=0));continue
                state,l,_=decision(state,event,'fixed_high',balance);balance-=l.used
                steps.append(dict(ok=int(state is not None),ticks=l.used,mix=l.mixture_attempts))
            q=[];v=0.
            for i,s in enumerate(steps):
                v+=GAMMA**i*utility(s['ok'],s['ticks'],s['mix']);q.append(v/sum(GAMMA**k for k in range(i+1)))
            paths.append(dict(steps=steps,q=q))
        rows.append(dict(j=j,first=r,paths=paths,q=[sum(x['q'][h] for x in paths)/len(paths) for h in range(4)]))
    assert a.turn==len(prefix)
    return dict(seed=seed,width=width,family=family,challenge=challenge,prefix_turns=len(prefix),bound=float(a.bound),nodes=a.nodes(),supports=a.supports(),budget=budget,x=features(a,e,budget),eligible=list(range(6)),horizon=4,actions=rows,audits=audit)

def main(split,challenge=False):
    rows=[]
    for seed in (CHALLENGE_SPLITS if challenge else SPLITS)[split]:
        for w in CHALLENGE_WIDTHS if challenge else WIDTHS:
            t=time.perf_counter();r=label(seed,w,challenge);rows.append(r);print(split,seed,w,r['nodes'],r['audits'],round(time.perf_counter()-t,3),flush=True)
            (ROOT/f'{"challenge21" if challenge else "fixtures21"}_{split}.json').write_text(json.dumps(rows,separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);p.add_argument('--challenge',action='store_true');a=p.parse_args();main(a.split,a.challenge)
