"""STATE-14 exact and approximate CPU benchmark, fixed synthetic workloads."""
import json,random,time,platform,tracemalloc
from mixture import *
from hybrid import Hybrid


def structured(n):
    full=(1<<n)-1
    return [Event('intersect',full^(1<<i),F(1,2)) for i in range(n-1)]+[Event('replace',1,F(1,2)),Event('intersect',full^1,F(1,2)),Event('reset',full,F(1,4))]


def execute(a,events):
    start=time.perf_counter(); stop=None; peak=a.cells()
    for e in events:
        try:a.step(e)
        except ResourceLimit as ex:stop=str(ex);break
        peak=max(peak,a.cells())
    elapsed=time.perf_counter()-start
    start=time.perf_counter(); report=a.report(); query=time.perf_counter()-start
    assert sum(report)==1
    return dict(turns=a.turn,stop=stop,cells=a.cells(),peak_cells=peak,bound=float(a.bound),update_seconds=elapsed,query_seconds=query,components=len(a.parts) if isinstance(a,Mixture) else None,peak_proposals=a.peak_candidates if isinstance(a,Mixture) else None,routes=a.routes)


def stream(n,seed,length):
    rng=random.Random(seed); full=(1<<n)-1
    return [Event(rng.choices(OPS,weights=(2,7,1))[0],rng.randrange(1,full+1),F(rng.randrange(5),4)) for _ in range(length)]


def run():
    out={'python':platform.python_version(),'structured':[],'mixed':[],'oracle_checks':0}
    for n in (12,16,32,64):
        es=structured(n); a=Mixture(n,F(0),components=64,cells=8192); old=Hybrid(n,F(0))
        m=execute(a,es); h=execute(old,es)
        assert a.turn==len(es) and a.bound==0
        # Exact analytic report after the replacement, and after the subsequent
        # intersection/reset, validated with explicit reference where tractable.
        if n==12:
            p={a.full:F(1)}
            for e in es:p=push(p,e,a.full)
            assert a.explicit(65536)==p and a.report()==role_report(p,n)
        b=Mixture(n,F(0),components=64,cells=8192)
        tracemalloc.start();execute(b,es);_,peak=tracemalloc.get_traced_memory();tracemalloc.stop()
        out['structured'].append(dict(width=n,implicit_supports_before_replacement=1<<(n-1),mixture=m,state13=h,peak_traced_bytes=peak,explicit_oracle_checked=n==12))
    for n in (8,12,16,32):
        for seed in range(4):
            es=stream(n,20261214+seed,128);p={((1<<n)-1):F(1)}
            # Limit the exact reference before committing an oversized state.
            refs=[]
            for e in es:
                q=push(p,e,(1<<n)-1)
                if len(q)>8192:break
                refs.append(q);p=q
            row={'width':n,'seed':seed,'reference_turns':len(refs)}
            for name,make in [('state13',lambda:Hybrid(n,F(1,100),sparse_cap=128,merge_cap=64)),('mixture',lambda:Mixture(n,F(1,100),components=32,cells=2048,merge_cap=64)),('branch',lambda:Mixture(n,F(1,100),components=32,cells=2048,merge_cap=64,route='branch')),('adaptive',lambda:Mixture(n,F(1,100),components=32,cells=2048,merge_cap=64,route='adaptive'))]:
                stats=execute(make(),es); a=make(); checks=0; maxerr=F(0); oracle_unavailable=0
                for i,e in enumerate(es[:len(refs)]):
                    try:a.step(e)
                    except ResourceLimit:break
                    try:q=a.explicit(32768) if isinstance(a,Mixture) else a.exact_representation(32768)
                    except ResourceLimit:oracle_unavailable+=1;continue
                    error=tv(q,refs[i]);assert error<=a.bound<=F(1,100)
                    checks+=1;maxerr=max(maxerr,error)
                stats.update(oracle_checks=checks,max_tv=float(maxerr),oracle_unavailable=oracle_unavailable)
                row[name]=stats;out['oracle_checks']+=checks
            out['mixed'].append(row)
    # Deliberately exceed the component capacity using uncertain replacements.
    a=Mixture(16,F(0),components=4,cells=256);e=Event('replace',1,F(1,2))
    for i in range(3):a.step(Event('replace',i+1,F(1,2)))
    before=(a.parts,a.bound,a.turn,dict(a.routes),a.peak_candidates)
    try:a.step(Event('replace',4,F(1,2)))
    except ResourceLimit as ex:stop=str(ex)
    else:raise AssertionError('capacity test failed')
    assert (a.parts,a.bound,a.turn,a.routes,a.peak_candidates)==before
    out['capacity_failure']={'turns':a.turn,'components':len(a.parts),'stop':stop,'transactional':True}
    return out

if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
