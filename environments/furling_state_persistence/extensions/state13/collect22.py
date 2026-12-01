"""Reconstruct archived fixtures, plus fresh matched-mask decision pairs."""
import json,random,argparse,time
from pathlib import Path
from fractions import Fraction as F
from resource17 import ACTIONS,Ledger,STEP_TICKS,propose,features,decision,Diagram,Event,push,tv
from recursive19 import GAMMA,utility
from collect21 import fixture
from probe22 import Reads,acquire
ROOT=Path(__file__).resolve().parent
SPLITS={'train':range(189000,189016),'validation':range(190000,190008),'test':range(191000,191012)}


def diagnostics(a,e):
    r=Reads();d1,_=acquire(a,e,r,1);d2,_=acquire(a,e,r,2);return [d1,d2],r.used


def archive(split):
    out=[]
    for group in ('fixtures','challenge'):
        for row in json.loads((ROOT/f'{group}21_{split}.json').read_text()):
            a,p,pre,e,fs,budget,family=fixture(row['seed'],row['width'],group=='challenge')
            assert a.turn==row['prefix_turns'] and features(a,e,budget)==row['x']
            d,c=diagnostics(a,e);out.append(dict(**row,diag=d,reads=c,group=group))
    return out


def paired(seed,n):
    rng=random.Random(seed*100+n);a=Diagram(n,F(1,100));p={a.full:F(1)}
    bits=list(range(n-1));rng.shuffle(bits);k=5+seed%4;dead=bits[:3];var=bits[3:3+k]
    prefix=[Event('intersect',a.full^sum(1<<j for j in dead),F(1))]
    prefix += [Event('intersect',a.full^(1<<j),F(rng.choice((1,2,3)),4)) for j in var]
    for e in prefix:a.step(e);p=push(p,e,a.full)
    assert a.explicit(8192)==p
    budget=(100,250,500,1000,2500,8000)[seed%6];rate=F(1,2)
    masks=[a.full^sum(1<<j for j in dead[:2]),a.full^sum(1<<j for j in var[:2])]
    # Shared futures across both arms and all actions.
    future=[[Event('reset',a.full,F(1)),Event('replace',1,F(1,2))],
            [Event('intersect',a.full^sum(1<<j for j in var[-2:]),F(1,2)),Event('intersect',a.full^sum(1<<j for j in var[1:3]),F(3,4))]]
    rows=[]
    for arm,mask in enumerate(masks):
        e=Event('intersect',mask,rate); actions=[];audits=0
        for j,action in enumerate(ACTIONS):
            l=Ledger(min(STEP_TICKS,budget));b,rec=propose(a,e,action,l)
            if b is not None:
                assert tv(push(p,e,a.full),b.explicit(8192))<=b.bound;audits+=1
            paths=[]
            for es in future:
                state=b;left=budget-l.used;steps=[(int(b is not None),l.used,l.mixture_attempts)]
                for ev in es:
                    if state is None:steps.append((0,0,0));continue
                    state,lg,_=decision(state,ev,'fixed_high',left);left-=lg.used;steps.append((int(state is not None),lg.used,lg.mixture_attempts))
                v=0.;qs=[]
                for t,s in enumerate(steps):v+=GAMMA**t*utility(*s);qs.append(v/sum(GAMMA**i for i in range(t+1)))
                paths.append(qs)
            actions.append(dict(j=j,q=[sum(v[h] for v in paths)/len(paths) for h in range(3)],first=rec))
        d,c=diagnostics(a,e);rows.append(dict(seed=seed,width=n,arm=arm,group='paired',x=features(a,e,budget),eligible=list(range(6)),horizon=3,actions=actions,diag=d,reads=c,audits=audits))
    assert rows[0]['x']==rows[1]['x'] and rows[0]['diag'][1][5]==0 and rows[1]['diag'][1][5]>0
    return rows


def main(split):
    old=archive(split);rows=[]
    for seed in SPLITS[split]:
        for n in (16,24,32):
            rows.extend(paired(seed,n));print(split,seed,n,len(rows),flush=True)
    (ROOT/f'data22_{split}.json').write_text(json.dumps(dict(archive=old,paired=rows),separators=(',',':')))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=SPLITS);main(p.parse_args().split)
