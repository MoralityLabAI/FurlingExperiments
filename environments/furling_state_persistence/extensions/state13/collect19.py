"""Deterministic collection; each root writes its own receipt."""
import argparse,json
from pathlib import Path
from recursive19 import *
from followup15 import stress
ROOT=Path(__file__).resolve().parent

def collect(n,seed):
    a=make(n);es=list(stress(n,seed,64));used=0;data=[];hard_count=0
    for i,e in enumerate(es):
        rem=EPISODE_TICKS-used
        b,l,rows=old_decision(a,e,'high_first' if seed%2==0 else 'medium_first',rem)
        hard=(isinstance(a,Mixture) and not rows[0]['ok']) or isinstance(a,Diagram) or b is None
        if hard:
            hard_count+=1
            if (hard_count%3==1 or b is None) and i+HORIZON<=len(es):
                labels=rollout_labels(a,es[i:i+HORIZON],rem)
                data.append(dict(width=n,seed=seed,turn=i+1,remaining=rem,x=features(a,e,rem),actions=labels))
                print('label',n,seed,i+1,len(data),flush=True)
                (ROOT/f'data_{n}_{seed}.json').write_text(json.dumps(dict(complete=False,rows=data)))
        used+=l.used
        if b is None:break
        a=b
    out=dict(complete=True,width=n,seed=seed,visited=a.turn,rows=data,rollin_ticks=used)
    (ROOT/f'data_{n}_{seed}.json').write_text(json.dumps(out));print('done',n,seed,a.turn,len(data),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('width',type=int);p.add_argument('seed',type=int);a=p.parse_args();collect(a.width,a.seed)
