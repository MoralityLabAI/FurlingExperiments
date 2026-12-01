"""Fresh runtime comparison under shared episode and refinement caps."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from resource17 import ACTIONS,STEP_TICKS,EPISODE_TICKS,STEP_MIX_ATTEMPTS,Ledger,propose,features,decision,make,Mixture,ResourceLimit,push,tv
from voc18 import decide as voc_decide
from collect20 import workload
from refine21 import base_scores,correct,inputs,rank
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_high','voc_joint','frozen_1','frozen_4','residual_1','residual_2','residual_4','direct_2')
ROOTS=((24,188000,'stress',80000),(48,188001,'stress',150000),(64,188002,'stress',1500000),(24,188003,'paired',80000),(48,188004,'paired',150000),(64,188005,'paired',1500000))
LENGTH=48; TIMEOUT=12; PASS_CAP=512

def atomic(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,separators=(',',':')));os.replace(tmp,path)

def learned_decision(a,e,remaining,horizon,policy,base,models,passes_left):
    l=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];eligible=list(range(6))
    if isinstance(a,Mixture):
        j=ACTIONS.index('mixture');b,r=propose(a,e,'mixture',l);rows.append(r);eligible.remove(j)
        if b is not None:return b,l,rows,0
    eligible=[j for j in eligible if ACTIONS[j]=='mixture' or l.remaining()>0]
    if not eligible:return None,l,rows,0
    mode,d=policy.rsplit('_',1);d=int(d);count=0
    if passes_left<1:
        ordered=[j for action in ('H/direct','H/cluster','mixture','M/direct','M/cluster','L/direct') for j in eligible if ACTIONS[j]==action]
    else:
        x=features(a,e,remaining)
        if mode=='frozen':count=min(d,passes_left);q=base_scores(base,x,horizon,count)
        else:
            q=base_scores(base,x,horizon);count=1;inp=inputs(x,horizon,eligible)
            for _ in range(min(d,passes_left-1)):q=correct(models[mode]['11'],inp,q,mode);count+=1
        ordered=rank(q,eligible)
    for j in ordered:
        if ACTIONS[j]!='mixture' and not l.remaining():continue
        b,r=propose(a,e,ACTIONS[j],l);rows.append(r)
        if b is not None:return b,l,rows,count
    return None,l,rows,count

def run(n,es,policy,budget,base,models,model18,checkpoint=None):
    a=make(n);p={a.full:F(1)};ref=True;ticks=passes=failed=mix=audits=missing=0;max_tv=max_bound=F(0);seconds=0.;trace=[]
    def snapshot():return dict(completed=a.turn,total=len(es),ticks=ticks,passes=passes,failed_ticks=failed,mixture_attempts=mix,audits=audits,missing=missing,max_tv=float(max_tv),max_bound=float(max_bound),seconds=seconds,trace=trace)
    for i,e in enumerate(es):
        rem=budget-ticks;t=time.perf_counter();d=0
        if policy=='fixed_high':b,l,rows=decision(a,e,policy,rem)
        elif policy=='voc_joint':b,l,rows,_=voc_decide(a,e,rem,len(es)-i,model18,'voc_joint')
        else:b,l,rows,d=learned_decision(a,e,rem,len(es)-i,policy,base,models,PASS_CAP-passes)
        seconds+=time.perf_counter()-t;ticks+=l.used;passes+=d;failed+=sum(r['ticks'] for r in rows if not r['ok']);mix+=l.mixture_attempts
        assert ticks<=budget and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS and passes<=PASS_CAP
        trace.append(dict(turn=i+1,ticks=l.used,passes=d,committed=b is not None,attempts=rows))
        if b is None:
            if checkpoint:checkpoint(snapshot())
            break
        a=b;max_bound=max(max_bound,a.bound)
        if ref:
            q=push(p,e,a.full)
            if len(q)>4096:ref=False
            else:p=q
        if ref:
            try:q=a.explicit(4096)
            except ResourceLimit:missing+=1
            else:
                d=tv(p,q);assert d<=a.bound<=a.budget;max_tv=max(max_tv,d);audits+=1
        else:missing+=1
        if checkpoint:checkpoint(snapshot())
    return snapshot()

def path(i,p):return ROOT/f'eval21_{i}_{p}.json'
def worker(i,p):
    n,seed,family,budget=ROOTS[i];es=workload(n,seed,LENGTH,family);base=json.loads((ROOT/'models19.json').read_text())['progressive'];models=json.loads((ROOT/'models21.json').read_text());model18=json.loads((ROOT/'model18.json').read_text())['dataset']
    r=run(n,es,p,budget,base,models,model18,lambda z:atomic(path(i,p),dict(status='in_progress',**z)))
    atomic(path(i,p),dict(status='complete' if r['completed']==LENGTH else 'stop',**r))
def evaluate(i,p):
    target=path(i,p);target.unlink(missing_ok=True);t=time.perf_counter()
    try:r=subprocess.run([sys.executable,__file__,'worker',str(i),p],cwd=ROOT,capture_output=True,text=True,timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        row=json.loads(target.read_text()) if target.exists() else dict(completed=0,ticks=0,passes=0,failed_ticks=0,mixture_attempts=0,audits=0,missing=0,max_tv=0.,max_bound=0.,seconds=0.,trace=[])
        row.update(status='timeout',in_flight_unmeasured=True)
    else:
        if r.returncode:raise RuntimeError(r.stderr)
        row=json.loads(target.read_text());row['in_flight_unmeasured']=False
    n,seed,family,budget=ROOTS[i];row.update(width=n,seed=seed,family=family,budget=budget,policy=p,total=LENGTH,watchdog_seconds=time.perf_counter()-t);atomic(target,row)
    print(i,p,row['status'],row['completed'],row['ticks'],row['passes'],flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    else:
        with ThreadPoolExecutor(max_workers=3) as ex:list(ex.map(lambda z:evaluate(*z),[(i,p) for i in range(len(ROOTS)) for p in POLICIES]))
