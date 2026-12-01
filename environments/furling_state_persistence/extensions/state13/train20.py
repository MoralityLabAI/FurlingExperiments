"""Backward fitted early-exit policy on frozen STATE-19 predictions."""
import json,hashlib,collections,statistics
from pathlib import Path
import numpy as np
from sklearn.linear_model import Ridge
from meta20 import *
ROOT=Path(__file__).resolve().parent

def data(split):
    docs=[json.loads(p.read_text()) for p in sorted(ROOT.glob(f'collect20_{split}_*.json'))]
    return [r for a in docs if a['complete'] for r in a['rows']],docs

def make_samples(rows,net,augment):
    samples=[]
    for r in rows:
        horizons=sorted({min(r['horizon'],h) for h in (1,2,4,8)}) if augment else [r['horizon']]
        for horizon in horizons:
            h=encode(net,r['x'],horizon);scores=[]
            for _ in range(4):h,q=refine(net,h);scores.append(q)
            q={a['j']:a['q'][horizon-1] for a in r['actions']};u=[q[rank(s,r['eligible'])[0]] for s in scores]
            samples.append(dict(x=r['x'],h=horizon,eligible=r['eligible'],scores=scores,u=u,best=max(q.values()),seed=r['seed'],family=r['family'],width=r['width'],turn=r['turn']))
    return samples

def fit(samples,mode):
    gates={mode:{}}
    for d in reversed(range(1,5)):
        options=list(range(1,d)) if mode=='recall' else []
        if d<4:options.append(0)
        if not options:gates[mode][str(d)]={'options':[]};continue
        X=[];Y=[]
        for r in samples:
            X.append(gate_features(r['x'],r['h'],r['eligible'],r['scores'][:d]));u=r['u'];y=[]
            for j in options:
                if j:y.append(u[j-1]-u[d-1]);continue
                # Future targets use the already fitted downstream policy.
                for k in range(d+1,5):
                    selected=choose(gates,mode,r['x'],r['h'],r['eligible'],r['scores'][:k])
                    if selected:break
                y.append(u[selected-1]-u[d-1]-PRICE*(k-d))
            Y.append(y)
        X=np.array(X);mean=X.mean(0);scale=np.maximum(X.std(0),.1);m=Ridge(alpha=10.).fit((X-mean)/scale,np.array(Y));gates[mode][str(d)]=dict(options=options,mean=mean.tolist(),scale=scale.tolist(),coef=np.atleast_2d(m.coef_).tolist(),bias=np.atleast_1d(m.intercept_).tolist())
    return gates[mode]

def execute(sample,gates,policy):
    r=sample;u=r['u']
    if policy.startswith('fixed_'):d=j=int(policy[-1])
    elif policy=='hindsight':
        # Noncausal achievable oracle over available rankings and charged passes.
        d=j=max(range(1,5),key=lambda k:(u[k-1]-PRICE*k,-k))
    elif policy=='random_matched':raise ValueError('use expectation')
    else:
        for d in range(1,5):
            j=choose(gates,policy,r['x'],r['h'],r['eligible'],r['scores'][:d])
            if j:break
    return d,j,u[j-1]

def metrics(samples,gates):
    if not samples:return {'states':0}
    out={'states':len(samples),'changed_ranking':sum(len(set(rank(q,r['eligible'])[0] for q in r['scores']))>1 for r in samples),'deeper_improves':sum(max(r['u'][1:])>r['u'][0]+1e-12 for r in samples),'deeper_degrades':sum(min(r['u'][1:])<r['u'][0]-1e-12 for r in samples),'arms':{}}
    for policy in ('fixed_1','fixed_2','fixed_4','early','recall','hindsight','random_matched'):
        if policy=='random_matched':
            probs=gates['random_depth_probs']; values=[(sum((i+1)*w for i,w in enumerate(probs)),0,sum(u*w for u,w in zip(r['u'],probs))) for r in samples]
        else:values=[execute(r,gates,policy) for r in samples]
        out['arms'][policy]=dict(mean_passes=statistics.mean(d for d,j,v in values),mean_regret=statistics.mean(r['best']-v for r,(d,j,v) in zip(samples,values)),mean_net_utility=statistics.mean(v-PRICE*d for d,j,v in values),recalls=sum(j<d for d,j,v in values) if policy!='random_matched' else None,depth_counts=dict(collections.Counter(d for d,j,v in values)) if policy!='random_matched' else None)
    return out

def main():
    net=json.loads((ROOT/'models19.json').read_text())['progressive'];train,train_docs=data('train');val,val_docs=data('validation');test,test_docs=data('test');samples=make_samples(train,net,True);v=make_samples(val,net,False);t=make_samples(test,net,False)
    gates={mode:fit(samples,mode) for mode in ('early','recall')};freq=collections.Counter(execute(r,gates,'recall')[0] for r in v);gates['random_depth_probs']=[freq[i]/len(v) for i in range(1,5)]
    (ROOT/'gates20.json').write_text(json.dumps(gates,separators=(',',':')))
    out={'train_states':len(train),'derived_training_horizons':len(samples),'validation':metrics(v,gates),'test':metrics(t,gates),'test_by_family':{f:metrics([r for r in t if r['family']==f],gates) for f in ('stress','paired')},'collection':[dict({k:v for k,v in a.items() if k!='rows'},sampled=len(a['rows'])) for a in train_docs+val_docs+test_docs],'base_model_sha256':hashlib.sha256((ROOT/'models19.json').read_bytes()).hexdigest(),'gate_sha256':hashlib.sha256((ROOT/'gates20.json').read_bytes()).hexdigest()}
    (ROOT/'offline20.json').write_text(json.dumps(out,indent=2));print(json.dumps({k:v for k,v in out.items() if k not in ('collection',)},indent=2))
if __name__=='__main__':main()
