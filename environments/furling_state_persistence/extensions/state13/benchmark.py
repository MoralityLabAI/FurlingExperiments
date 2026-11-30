"""Hybrid runtime benchmark. Exact sparse reference is capped before expansion."""
import json, random, time, platform, tracemalloc
from fractions import Fraction as F
from hybrid import *


def structured(n, size):
    full=(1<<n)-1
    for i in range(0,n-1,size):
        group=sum(1<<j for j in range(i,min(i+size,n-1)))
        yield Event('intersect',full^group,F(1,2))


def execute(n,events,trace=False):
    a=Hybrid(n,F(1,100)); stop=None
    if trace: tracemalloc.start()
    t=time.perf_counter(); peak=a.cells()
    for e in events:
        try: a.step(e)
        except ResourceLimit as ex: stop=str(ex); break
        peak=max(peak,a.cells())
    elapsed=time.perf_counter()-t
    t=time.perf_counter(); report=a.report(); query=time.perf_counter()-t
    if trace:
        _,mem=tracemalloc.get_traced_memory();tracemalloc.stop()
    else: mem=None
    return a,{'completed':a.turn,'stop':stop,'mode':a.mode(),'support_count':a.support_count(),'cells':a.cells(),'peak_cells':peak,'bound':float(a.bound),'update_seconds':elapsed,'query_seconds':query,'peak_traced_bytes':mem,'report_sum':str(sum(report)),'routes':a.routes}


def reference(n,events,cap=4096):
    full=(1<<n)-1;p={full:F(1)}; done=0; stop=None;t=time.perf_counter()
    for e in events:
        # At most twice cap cells are temporarily generated.
        q=push(p,e,full)
        if len(q)>cap:stop='explicit support cap';break
        p=q;done+=1
    elapsed=time.perf_counter()-t;t=time.perf_counter();report=role_report(p,n);query=time.perf_counter()-t
    return p,dict(completed=done,stop=stop,supports=len(p),update_seconds=elapsed,query_seconds=query),report


def mixed(n,seed,length):
    rng=random.Random(seed);full=(1<<n)-1
    # Include arbitrary replacements, resets, and intersections; no scripted periodic reset.
    for i in range(length):
        op=rng.choices(OPS,weights=(2,7,1))[0]
        mask=rng.randrange(1,full+1)
        yield Event(op,mask,F(rng.choice((0,1,2,3,4)),4))


def run():
    structure=[]
    for n in (8,12,16,32,64):
        for size in (1,2,4):
            events=list(structured(n,size));a,h=execute(n,events); _,mem=execute(n,events,trace=True);p,r,report=reference(n,events)
            expected=1<<len(events)
            assert a.support_count()==expected and a.bound==0 and a.turn==len(events)
            if r['completed']==len(events):
                assert a.exact_representation()==p and a.report()==report
            structure.append({'width':n,'group_size':size,'expected_supports':expected,'hybrid':h,'reference':r,'peak_traced_bytes':mem['peak_traced_bytes'],'oracle_report_checked':r['completed']==len(events)})
    rows=[];checks=0
    for n in (8,12,16,32):
        for seed in range(4):
            a=Hybrid(n,F(1,100),sparse_cap=128,merge_cap=64);p={a.full:F(1)};max_tv=F(0);stop=None;t=time.perf_counter(); peak=0
            for e in mixed(n,seed+20261201,128):
                q=push(p,e,a.full)
                if len(q)>8192:stop='reference cap';break
                try:a.step(e)
                except ResourceLimit as ex:stop=str(ex);break
                p=q; actual=tv(p,a.exact_representation(8192));assert actual<=a.bound<=a.budget
                max_tv=max(max_tv,actual);checks+=1;peak=max(peak,a.cells())
            rows.append(dict(width=n,seed=seed,completed=a.turn,stop=stop,max_tv=float(max_tv),bound=float(a.bound),peak_cells=peak,routes=a.routes,seconds=time.perf_counter()-t))
    # Correlation and refusal diagnostic: dense uniform distribution cannot convert under cap.
    a=Hybrid(32,F(1,100),sparse_cap=128,merge_cap=64)
    for e in structured(32,1):a.step(e)
    before=(a.state,a.bound,a.turn,dict(a.routes));stop=None
    try:a.step(Event('replace',1,F(1,2)))
    except ResourceLimit as ex:stop=str(ex)
    assert stop and (a.state,a.bound,a.turn,a.routes)==before
    return {'python':platform.python_version(),'structured':structure,'mixed':rows,'mixed_checks':checks,'diagnostic':{'support_count':a.support_count(),'stop':stop,'transactional':True}}

if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
