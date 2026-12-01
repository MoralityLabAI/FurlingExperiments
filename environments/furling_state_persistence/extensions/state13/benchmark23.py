"""STATE-23: frozen ordinary and repeated low-impact benchmark, bounded workers."""
import json, random, sys, subprocess, time, os, argparse
from pathlib import Path
from fractions import Fraction as F
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from resource17 import Diagram, Event, make, push, tv, ResourceLimit, STEP_TICKS, STEP_MIX_ATTEMPTS
from collect20 import workload
from skip23 import Controller,POLICIES
ROOT=Path(__file__).resolve().parent
ROOTS=[(w,194000+i,f,b,48) for i,(w,f,b) in enumerate(((24,'stress',80000),(48,'stress',150000),(64,'stress',1500000),(24,'paired',80000),(48,'paired',150000),(64,'paired',1500000)))]
ROOTS += [(w,195000+i,f,b,24) for i,(w,f,b) in enumerate(((24,'repeat',512),(48,'repeat',512),(64,'repeat',512),(24,'flush',1800),(48,'flush',1800),(64,'flush',1800),(24,'alternating',1800),(48,'alternating',1800),(64,'alternating',1800)))]
TIMEOUT=18
AUDIT_CAP=4096

def fixture(n,seed,family,length):
    if family in ('stress','paired'):
        a=make(n);return a,{a.full:F(1)},workload(n,seed,length,family)
    rng=random.Random(seed);a=Diagram(n);bits=list(range(n-1));rng.shuffle(bits);var=bits[:12];p={a.full:F(1)}
    for i,j in enumerate(var):
        r=F(63,64) if i==0 and family=='flush' else F(127,128) if i<2 else F(rng.choice((1,2,3)),4)
        e=Event('intersect',a.full^(1<<j),r);a.step(e);p=push(p,e,a.full)
    assert a.supports()==4096 and a.explicit(AUDIT_CAP)==p and a.bound==0
    a.turn=0;events=[]
    for i in range(length):
        j=var[i%2] if family=='alternating' else var[0]
        events.append(Event('intersect',a.full^(1<<j),F(1,2)))
    return a,p,events

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,separators=(',',':')));os.replace(tmp,path)

def run(i,policy,checkpoint=None):
    n,seed,family,budget,length=ROOTS[i];a,p,es=fixture(n,seed,family,length);c=Controller(a,policy)
    ticks=attempts=mix=failed_ticks=audits=missing=0;max_tv=max_bound=F(0);seconds=0.;counts=Counter();trace=[];ref=True;cached_q=None;cached_repr=None
    def snap():return dict(completed=c.state.turn,total=length,ticks=ticks,reads=c.reads,attempts=attempts,mixture_attempts=mix,failed_ticks=failed_ticks,audits=audits,missing=missing,max_tv=float(max_tv),max_bound=float(max_bound),final_bound=str(c.state.bound),seconds=seconds,counts=dict(counts),trace=trace)
    for j,e in enumerate(es):
        t=time.perf_counter();b,l,rs,detail=c.step(e,budget-ticks);seconds+=time.perf_counter()-t
        ticks+=l.used;mix+=l.mixture_attempts;attempts+=l.attempts;failed_ticks+=sum(r['ticks'] for r in rs if not r['ok'])
        assert ticks<=budget and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS and c.reads<=c.read_cap
        trace.append(dict(turn=j+1,committed=b is not None,ticks=l.used,attempts=rs,**detail))
        if b is None:
            counts['stop']+=1
            if checkpoint:checkpoint(snap())
            break
        counts[detail['kind']]+=1;counts['cache_hits']+=bool(detail['cache_hit']);max_bound=max(max_bound,b.bound);assert b.turn==j+1 and b.bound<=b.budget
        if ref:
            q=push(p,e,b.full)
            if len(q)>AUDIT_CAP:ref=False
            else:p=q
        if ref:
            rep=(b.m,b.root) if isinstance(b,Diagram) else b.parts
            same=(rep==cached_repr if isinstance(rep,tuple) else rep is cached_repr)
            if not same:
                try:cached_q=b.explicit(AUDIT_CAP)
                except ResourceLimit:cached_q=None
                cached_repr=rep
            if cached_q is None:missing+=1
            else:
                error=tv(p,cached_q);assert error<=b.bound,(policy,i,j,error,b.bound);max_tv=max(max_tv,error);audits+=1
        else:missing+=1
        if checkpoint:checkpoint(snap())
    return snap()

def file(i,p):return ROOT/f'eval23_{i}_{p}.json'
def worker(i,p):
    r=run(i,p,lambda x:atomic(file(i,p),dict(status='in_progress',**x)))
    atomic(file(i,p),dict(status='complete' if r['completed']==r['total'] else 'stop',**r))
def evaluate(i,p):
    path=file(i,p);path.unlink(missing_ok=True);t=time.perf_counter()
    try:r=subprocess.run([sys.executable,__file__,'worker',str(i),p],cwd=ROOT,capture_output=True,text=True,timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        row=json.loads(path.read_text()) if path.exists() else dict(completed=0,ticks=0,reads=0,attempts=0,mixture_attempts=0,failed_ticks=0,audits=0,missing=0,max_tv=0.,max_bound=0.,seconds=0.,counts={},trace=[])
        row.update(status='timeout',in_flight_unmeasured=True)
    else:
        if r.returncode:raise RuntimeError(r.stderr)
        row=json.loads(path.read_text());row['in_flight_unmeasured']=False
    n,seed,family,budget,length=ROOTS[i];row.update(width=n,seed=seed,family=family,budget=budget,total=length,policy=p,watchdog_seconds=time.perf_counter()-t);atomic(path,row)
    print(i,p,row['status'],row['completed'],row['ticks'],row['reads'],row['counts'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('worker','group'));p.add_argument('i',type=int);p.add_argument('policy',choices=POLICIES,nargs='?');a=p.parse_args()
    if a.mode=='worker':worker(a.i,a.policy)
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda k:evaluate(a.i,k),POLICIES))
