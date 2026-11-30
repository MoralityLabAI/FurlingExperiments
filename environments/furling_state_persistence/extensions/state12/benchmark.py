"""STATE-12 reproducible sparse CPU gym; no model endpoint."""
from __future__ import annotations
import argparse, json, random, time, tracemalloc, platform
from sparse_memory import D,Q,Event,SparseMemory,CapacityError,tv,uniform_branching_lower_bound


def events(width,length,seed,regime):
    rng=random.Random(seed); full=(1<<width)-1
    for i in range(length):
        if regime=='intersection' and i%12==11:
            yield Event('reset',full,Q); continue
        u=rng.random(); op='intersect' if u < (.82 if regime=='intersection' else .50) else 'replace' if u < (.94 if regime=='intersection' else .80) else 'reset'
        if op=='intersect' and regime=='intersection':
            mask=full ^ (1<<rng.randrange(width)) if width>1 else full
        else: mask=rng.randrange(1,full+1)
        rate=rng.choice((0,64,128,256,384,512,768,896,1024))
        if regime=='intersection' and rate==1024: rate=512
        yield Event(op,mask,rate)


def run_path(width,stream,mode,budget,cap=None):
    a=SparseMemory(width,budget if mode!='reference' else D,cap=cap,prune=mode!='reference',contraction=mode!='no_contraction')
    t=time.perf_counter(); done=0; occ=0; stop=None
    for e in stream:
        try: a.step(e)
        except CapacityError as ex: stop=str(ex); break
        done+=1; occ+=len(a.mass)
    return a,dict(seconds=time.perf_counter()-t,completed=done,stop=stop,mean_supports=occ/max(1,done),peak_supports=a.peak,peak_pre=a.peak_pre,bound=a.bound/D)


def paired_audit(width,stream,budget,cap):
    ref=SparseMemory(width,D,prune=False,cap=4096)
    paths={'adaptive':SparseMemory(width,budget,cap=cap),'no_contraction':SparseMemory(width,budget,cap=cap,contraction=False)}
    stats={m:{'max_tv':0.,'max_bound':0.,'checks':0,'failure':None} for m in paths}
    for i,e in enumerate(stream,1):
        ref.step(e)
        for m,a in paths.items():
            z=stats[m]
            if z['failure'] is not None: continue
            try: a.step(e)
            except CapacityError as ex: z['failure']=str(ex); continue
            difference=sum(abs(a.mass.get(s,0)-ref.mass.get(s,0)) for s in a.mass.keys()|ref.mass.keys())
            assert difference<=2*(a.bound+ref.bound), (m,i,difference,a.bound,ref.bound)
            assert a.bound<=budget
            z['checks']+=1; z['max_tv']=max(z['max_tv'],difference/(2*D)); z['max_bound']=max(z['max_bound'],a.bound/D)
    for m,a in paths.items():
        z=stats[m]; z['final_tv']=tv(a.mass,ref.mass) if z['failure'] is None else None
        z['reference_bound']=ref.bound/D
        z['final_error_upper']=min(1.,z['final_tv']+z['reference_bound']) if z['final_tv'] is not None else None
    return stats


def memory(width,stream,mode,budget,cap):
    tracemalloc.start()
    try:
        _,row=run_path(width,stream,mode,budget,cap); _,peak=tracemalloc.get_traced_memory()
    finally: tracemalloc.stop()
    return {'peak_traced_bytes':peak,'completed':row['completed']}


def branching(width,cap,budget):
    full=(1<<width)-1; a=SparseMemory(width,budget,cap=cap); failure=None
    for i in range(width-1):
        snapshot=(dict(a.mass),a.bound,a.turn)
        try: a.step(Event('intersect',full^(1<<i),Q//2))
        except CapacityError as ex:
            assert snapshot==(a.mass,a.bound,a.turn); failure=str(ex); break
    return {'width':width,'cap':cap,'target_uniform_supports':1<<(width-1),'lower_bound_tv':float(uniform_branching_lower_bound(width,cap)), 'completed_removals':a.turn,'required_removals':width-1,'failure':failure}


def main(roots=4):
    budget=D//100; cap=2048; rows=[]; audits=0
    for regime in ('balanced','intersection'):
        for width in (12,16,24,32):
            for length in (128,512):
                for seed in range(roots):
                    stream=list(events(width,length,20261201+seed,regime))
                    ref,refrow=run_path(width,stream,'reference',budget,cap=4096)
                    row=dict(regime=regime,width=width,length=length,seed=seed,reference=refrow)
                    for mode in ('adaptive','no_contraction'):
                        _,row[mode]=run_path(width,stream,mode,budget,cap)
                    if refrow['stop'] is not None:
                        row['audit_status']='reference_capacity_failure'; rows.append(row); continue
                    row['audit']=paired_audit(width,stream,budget,cap); audits+=sum(x['checks'] for x in row['audit'].values())
                    if seed==0 and length==128:
                        row['memory']={m:memory(width,stream,m,budget,4096 if m=='reference' else cap) for m in ('reference','adaptive','no_contraction')}
                    rows.append(row)
    return {'python':platform.python_version(),'budget':budget/D,'grid_mass_units':D,'rate_denominator':Q,'cap':cap,'roots_per_condition':roots,'timestep_checks':audits,'rows':rows,'branching':[branching(w,cap,budget) for w in (12,16,24,32)]}

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--roots',type=int,default=4); a=p.parse_args(); print(json.dumps(main(a.roots),indent=2))
