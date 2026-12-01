"""STATE-15: learned routing with the STATE-14 certificate gate."""
from copy import copy
from fractions import Fraction as F
from math import log2
import random
from time import perf_counter
from mixture import Mixture, Event, ResourceLimit, OPS, push, tv

ACTIONS=('hybrid','adaptive','branch')
FAIL=1000.

def make(n):
    return Mixture(n,F(1,100),components=24,cells=32*n,merge_cap=64)

def stream(n,seed,length,family):
    rng=random.Random(seed); full=(1<<n)-1
    for i in range(length):
        if family=='burst':
            k=i%12
            if k==0: yield Event('reset',full,F(1)); continue
            if k<=7:
                bits=rng.sample(range(n-1),rng.randint(1,min(3,n-1)))
                yield Event('intersect',full^sum(1<<j for j in bits),F(1,2)); continue
        op=rng.choices(OPS,weights=(2,7,1))[0]
        yield Event(op,rng.randrange(1,full+1),F(rng.randrange(5),4))

def features(a,e):
    n=a.width; parts=a.parts
    atoms=sum(b.support_count() for _,b in parts)
    anchor=sum(w for w,b in parts if b.guaranteed()&e.mask)
    touched=sum(float(w)*sum(any(s&~e.mask for s in f.p) for f in b.factors) for w,b in parts)
    return [n/32,len(parts)/a.cap,a.cells()/a.cell_cap,log2(max(1,atoms))/n,
            float(a.bound/a.budget),float(max(w for w,_ in parts)),float(anchor),touched/n,
            max(len(f.p) for _,b in parts for f in b.factors)/a.merge_cap,
            e.mask.bit_count()/n,float(e.rate),*[float(e.op==o) for o in OPS]]

def attempt(a,e,action):
    # STATE-14 commits new fields only after passing the certificate; its
    # existing block distributions are read-only during step().
    b=copy(a); b.routes=dict(a.routes); b.route=action
    try: receipt=b.step(e)
    except ResourceLimit: return None,None
    assert b.bound<=b.budget and b.turn==a.turn+1
    cost=1+b.cells()/b.width+receipt['proposed']/4+(1 if action=='adaptive' else 0)
    return b,cost

def teacher(a,events):
    """Two-step hindsight cost; only the teacher sees the next event."""
    result=[]
    for action in ACTIONS:
        b,cost=attempt(a,events[0],action)
        if b is None: result.append(FAIL*len(events)); continue
        if len(events)>1:
            costs=[attempt(b,events[1],k)[1] for k in ACTIONS]
            cost+=min(v if v is not None else FAIL for v in costs)
        result.append(cost)
    return result

def collect():
    X=[]; Y=[]; roots=[]
    for family in ('mixed','burst'):
        for n in (8,16,24):
            for root in range(5):
                seed=150000+root; es=list(stream(n,seed,48,family)); a=make(n)
                roots.append([family,n,seed])
                for i,e in enumerate(es):
                    if i%2==0:
                        X.append(features(a,e)); Y.append(teacher(a,es[i:i+2]))
                    preferred=(root+i)%len(ACTIONS)
                    for k in ACTIONS[preferred:]+ACTIONS[:preferred]:
                        b,_=attempt(a,e,k)
                        if b is not None: break
                    if b is None: break
                    a=b
    return X,Y,roots

def fit(X,Y,seed):
    from sklearn.tree import DecisionTreeRegressor
    t=DecisionTreeRegressor(max_depth=6,min_samples_leaf=8,random_state=seed).fit(X,Y).tree_
    return {'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'left':t.children_left.tolist(),
            'right':t.children_right.tolist(),'value':t.value[:,:,0].tolist()}

def predict(tree,x):
    i=0
    while tree['left'][i]!=-1:
        i=tree['left'][i] if x[tree['feature'][i]]<=tree['threshold'][i] else tree['right'][i]
    return tree['value'][i]

def order(a,es,policy,tree=None):
    if policy=='learned': scores=predict(tree,features(a,es[0]))
    elif policy=='lookahead': scores=teacher(a,es[:2])
    elif policy=='greedy': scores=[v if v is not None else FAIL for _,v in (attempt(a,es[0],k) for k in ACTIONS)]
    elif policy.startswith('safe_'):
        first=policy[5:]
        if first not in ACTIONS: raise ValueError('unknown route')
        return (first,)+tuple(k for k in ACTIONS if k!=first)
    else: return (policy,)
    return tuple(ACTIONS[i] for i in sorted(range(len(ACTIONS)),key=lambda i:(scores[i],i)))

def run(n,events,policy,tree=None):
    a=make(n); cost=0.; attempts=0; misses=0; chosen={k:0 for k in ACTIONS}; cells=0; peak=a.cells(); states=[]
    start=perf_counter()
    for i,e in enumerate(events):
        ranked=order(a,events[i:i+2],policy,tree)
        for action in ranked:
            attempts+=1; b,c=attempt(a,e,action)
            if b is not None: break
            misses+=1
        if b is None: break
        a=b; cost+=c; chosen[action]+=1; cells+=a.cells(); peak=max(peak,a.cells()); states.append(a)
    return {'completed':a.turn,'total':len(events),'proxy_cost':cost,'penalized_cost':cost+FAIL*(len(events)-a.turn),
            'attempts':attempts,'failed_attempts':misses,'mean_cells':cells/max(1,a.turn),'peak_cells':peak,
            'bound':float(a.bound),'seconds':perf_counter()-start,'chosen':chosen}, states

def audit(n,events,states,cap=8192):
    p={(1<<n)-1:F(1)}; checks=missing=0; err=F(0)
    for i,(e,a) in enumerate(zip(events,states)):
        q=push(p,e,(1<<n)-1)
        if len(q)>cap:
            missing+=len(states)-i;break
        p=q
        try: d=tv(a.explicit(cap),p)
        except ResourceLimit: missing+=1;continue
        assert d<=a.bound<=a.budget; checks+=1;err=max(err,d)
    return {'audits':checks,'unavailable':missing,'max_tv':float(err)}
