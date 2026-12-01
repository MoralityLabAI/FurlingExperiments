"""Fresh runtime evaluation; diagnostics have a separate read budget."""
import json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from fractions import Fraction as F
from resource17 import ACTIONS,STEP_TICKS,STEP_MIX_ATTEMPTS,Ledger,propose,features,decision,make,Mixture,Diagram,ResourceLimit,push,tv
from voc18 import decide as voc_decide
from collect20 import workload
from refine21 import base_scores,correct,inputs,rank
from probe22 import Reads,acquire,certified_identity,payload,EPISODE_READ_CAP
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_high','voc_joint','frozen_1','blind_2','evidence_1','evidence_2','evidence_identity','identity_only')
ROOTS=((24,192000,'stress',80000),(48,192001,'stress',150000),(64,192002,'stress',1500000),(24,192003,'paired',80000),(48,192004,'paired',150000),(64,192005,'paired',1500000))
LENGTH=48;TIMEOUT=12;PASS_CAP=512


def save(path,row):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row,separators=(',',':')));os.replace(tmp,path)


def choose(a,e,remaining,horizon,policy,base,models,passes_left,reads_left):
    l=Ledger(min(STEP_TICKS,max(0,remaining)));rows=[];eligible=list(range(6));p=0;read=Reads(reads_left);seconds=0.;skipped=False;available=[]
    def finish(b):return b,l,rows,dict(passes=p,reads=read.used,probe_seconds=seconds,identity=skipped,available=available)
    if isinstance(a,Mixture):
        j=ACTIONS.index('mixture');b,r=propose(a,e,'mixture',l);rows.append(r);eligible.remove(j)
        if b is not None:return finish(b)
    eligible=[j for j in eligible if ACTIONS[j]=='mixture' or l.remaining()>0]
    if not eligible:return finish(None)
    # Identity proof can run even at zero DD budget. It uses only the separately
    # allocated read budget, and no predictive score authorizes this shortcut.
    if isinstance(a,Diagram) and policy in ('evidence_identity','identity_only'):
        t=time.perf_counter();b,d2,change=certified_identity(a,e,read);seconds+=time.perf_counter()-t;available.append(bool(d2[0]))
        if b is not None:skipped=True;return finish(b)
    else:d2=None
    if not passes_left:
        order=[j for k in ('H/direct','H/cluster','mixture','M/direct','M/cluster','L/direct') for j in eligible if ACTIONS[j]==k]
    else:
        x=features(a,e,remaining);q=base_scores(base,x,horizon);p=1
        # Fitted data contains DD states only. All matched neural policies use
        # the same frozen scorer for mixture states after the mandatory prefix.
        if isinstance(a,Diagram) and policy not in ('frozen_1','identity_only'):
            arm='blind' if policy=='blind_2' else 'evidence';depth=1 if policy=='evidence_1' else 2
            inp=inputs(x,horizon,eligible);d=[[0.]*9,[0.]*7]
            for stage in range(1,min(depth,passes_left-1)+1):
                if arm=='evidence':
                    t=time.perf_counter()
                    if stage==2 and d2 is not None:d[1]=d2
                    else:d[stage-1],_=acquire(a,e,read,stage);available.append(bool(d[stage-1][0]))
                    seconds+=time.perf_counter()-t
                q=correct(models[arm]['11'],payload(inp,d,stage),q,'residual');p+=1
        order=rank(q,eligible)
    for j in order:
        if ACTIONS[j]!='mixture' and not l.remaining():continue
        b,r=propose(a,e,ACTIONS[j],l);rows.append(r)
        if b is not None:return finish(b)
    return finish(None)


def run(n,es,policy,budget,base,models,model18,checkpoint=None):
    a=make(n);ref={a.full:F(1)};live=True;total={k:0 for k in ('ticks','failed_ticks','mixture_attempts','passes','reads','identities','audits','missing','probe_seconds','seconds','probes','unavailable_probes')};err=bound=F(0);trace=[]
    def snap():return dict(completed=a.turn,total=len(es),**total,max_tv=float(err),max_bound=float(bound),trace=trace)
    for i,e in enumerate(es):
        rem=budget-total['ticks'];t=time.perf_counter();meta=dict(passes=0,reads=0,probe_seconds=0.,identity=False,available=[])
        if policy=='fixed_high':b,l,rs=decision(a,e,policy,rem)
        elif policy=='voc_joint':b,l,rs,_=voc_decide(a,e,rem,len(es)-i,model18,'voc_joint')
        else:b,l,rs,meta=choose(a,e,rem,len(es)-i,policy,base,models,PASS_CAP-total['passes'],EPISODE_READ_CAP-total['reads'])
        total['seconds']+=time.perf_counter()-t;total['ticks']+=l.used;total['failed_ticks']+=sum(r['ticks'] for r in rs if not r['ok']);total['mixture_attempts']+=l.mixture_attempts
        for k in ('passes','reads','probe_seconds'):total[k]+=meta[k]
        total['identities']+=meta['identity'];total['probes']+=len(meta['available']);total['unavailable_probes']+=sum(not x for x in meta['available'])
        assert total['ticks']<=budget and total['reads']<=EPISODE_READ_CAP and total['passes']<=PASS_CAP and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS
        trace.append(dict(turn=i+1,committed=b is not None,ticks=l.used,attempts=rs,**meta))
        if b is None:
            if checkpoint:checkpoint(snap())
            break
        assert b.turn==a.turn+1 and b.bound<=b.budget;a=b;bound=max(bound,a.bound)
        if live:
            q=push(ref,e,a.full)
            if len(q)>4096:live=False
            else:ref=q
        if live:
            try:q=a.explicit(4096)
            except ResourceLimit:total['missing']+=1
            else:
                z=tv(ref,q);assert z<=a.bound<=a.budget;err=max(err,z);total['audits']+=1
        else:total['missing']+=1
        if checkpoint:checkpoint(snap())
    return snap()


def path(i,p):return ROOT/f'eval22_{i}_{p}.json'
def worker(i,p):
    n,seed,family,budget=ROOTS[i];base=json.loads((ROOT/'models19.json').read_text())['progressive'];models=json.loads((ROOT/'models22.json').read_text());m18=json.loads((ROOT/'model18.json').read_text())['dataset'];es=workload(n,seed,LENGTH,family)
    r=run(n,es,p,budget,base,models,m18,lambda row:save(path(i,p),dict(status='in_progress',**row)))
    save(path(i,p),dict(status='complete' if r['completed']==LENGTH else 'stop',**r))
def evaluate(i,p):
    f=path(i,p);f.unlink(missing_ok=True);t=time.perf_counter()
    try:r=subprocess.run([sys.executable,__file__,'worker',str(i),p],cwd=ROOT,capture_output=True,text=True,timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        row=json.loads(f.read_text()) if f.exists() else dict(completed=0,total=LENGTH)
        row.update(status='timeout',in_flight_unmeasured=True)
    else:
        if r.returncode:raise RuntimeError(r.stderr)
        row=json.loads(f.read_text());row['in_flight_unmeasured']=False
    n,seed,family,budget=ROOTS[i];row.update(width=n,seed=seed,family=family,budget=budget,policy=p,watchdog_seconds=time.perf_counter()-t);save(f,row)
    print(i,p,row['status'],row['completed'],row.get('ticks'),row.get('reads'),row.get('identities'),flush=True)
if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),sys.argv[3])
    else:
        with ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(lambda pair:evaluate(*pair),[(i,p) for i in range(len(ROOTS)) for p in POLICIES]))
