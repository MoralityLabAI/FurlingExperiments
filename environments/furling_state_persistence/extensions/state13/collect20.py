"""Fresh grouped data for metacognition; one row per sampled hard decision."""
import argparse,json,os,random
from pathlib import Path
from recursive19 import GAMMA,utility
from resource17 import *
from followup15 import stress
ROOT=Path(__file__).resolve().parent

def workload(n,seed,length,family):
    if family=='stress': return list(stress(n,seed,length))
    rng=random.Random(seed);full=(1<<n)-1; es=[]
    for i in range(length):
        if i%16<10:
            j=rng.randrange(n//2-1);mask=full^((1<<j)|(1<<(j+n//2)))
            es.append(Event('intersect',mask,F(rng.choice((1,2,3)),4)))
        else:
            op=rng.choices(OPS,weights=(4,5,1))[0];es.append(Event(op,rng.randrange(1,full+1),F(rng.randrange(5),4)))
    return es

def labels(a,es,remaining,ledger,eligible):
    out=[]
    for j in eligible:
        l=Ledger(ledger.remaining(),mixture_attempts=ledger.mixture_attempts)
        b,r=propose(a,es[0],ACTIONS[j],l); steps=[dict(ok=int(b is not None),ticks=l.used,mix=r['mixture_attempts'])];balance=remaining-ledger.used-l.used
        for e in es[1:]:
            if b is None:steps.append(dict(ok=0,ticks=0,mix=0));continue
            b,l2,_=decision(b,e,'fixed_high',balance);balance-=l2.used;steps.append(dict(ok=int(b is not None),ticks=l2.used,mix=l2.mixture_attempts))
        v=0.;q=[]
        for i,s in enumerate(steps):
            v+=GAMMA**i*utility(s['ok'],s['ticks'],s['mix']);q.append(v/sum(GAMMA**k for k in range(i+1)))
        out.append(dict(j=j,steps=steps,q=q))
    return out

def save(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,separators=(',',':')));os.replace(tmp,path)

def collect(n,seed,length,family,split):
    a=make(n);es=workload(n,seed,length,family);used=0;rows=[];hard=0;path=ROOT/f'collect20_{split}_{family}_{n}_{seed}.json'
    def snap(done):save(path,dict(complete=done,width=n,seed=seed,family=family,split=split,visited=a.turn,used=used,rows=rows))
    for i,e in enumerate(es):
        rem=EPISODE_TICKS-used; l=Ledger(min(STEP_TICKS,max(0,rem)));eligible=list(range(6))
        if isinstance(a,Mixture):
            j=ACTIONS.index('mixture');b,r=propose(a,e,'mixture',l);eligible.remove(j)
            if b is not None:a=b;used+=l.used;continue
        eligible=[j for j in eligible if ACTIONS[j]=='mixture' or l.remaining()>0]
        hard+=1
        if eligible and hard%2==1:
            seq=es[i:i+8];rows.append(dict(width=n,seed=seed,family=family,split=split,turn=i+1,x=features(a,e,rem),eligible=eligible,actions=labels(a,seq,rem,l,eligible),horizon=len(seq)));snap(False)
        order=ranked(a,e,'high_first' if seed%2==0 else 'medium_first',rem)
        b=None
        for action in order:
            if ACTIONS.index(action) not in eligible:continue
            if action!='mixture' and not l.remaining():continue
            b,r=propose(a,e,action,l)
            if b is not None:break
        used+=l.used
        if b is None:break
        a=b
    snap(True);print(split,family,n,seed,a.turn,len(rows),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('width',type=int);p.add_argument('seed',type=int);p.add_argument('length',type=int);p.add_argument('family',choices=('stress','paired'));p.add_argument('split',choices=('train','validation','test'));a=p.parse_args();collect(a.width,a.seed,a.length,a.family,a.split)
