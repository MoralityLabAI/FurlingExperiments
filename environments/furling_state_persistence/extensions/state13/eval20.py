"""Frozen runtime test, checkpointed worker with explicit wall-clock watchdog."""
import json,subprocess,sys,time,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from collect20 import workload,save
from meta20 import run
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_1','fixed_2','fixed_4','early','recall','random_matched','fixed_high','voc_joint')
ROOTS=((24,181000,'stress'),(48,181001,'stress'),(64,181002,'stress'),(24,181003,'paired'),(48,181004,'paired'),(64,181005,'paired'))
LENGTH=48
TIMEOUT=8

def path(n,seed,family,policy):return ROOT/f'eval20_{n}_{seed}_{family}_{policy}.json'
def worker(n,seed,family,policy):
    net=json.loads((ROOT/'models19.json').read_text())['progressive'];gates=json.loads((ROOT/'gates20.json').read_text());model18=json.loads((ROOT/'model18.json').read_text())['dataset'];tree=json.loads((ROOT/'tree17.json').read_text());events=workload(n,seed,LENGTH,family);p=path(n,seed,family,policy)
    def checkpoint(row):save(p,dict(status='in_progress',**row))
    r=run(n,events,policy,net,gates,model18,tree,seed,checkpoint);save(p,dict(status='complete' if r['completed']==LENGTH else 'stop',**r))

def evaluate(n,seed,family,policy):
    p=path(n,seed,family,policy);p.unlink(missing_ok=True);t=time.perf_counter()
    try:r=subprocess.run([sys.executable,__file__,'worker',str(n),str(seed),family,policy],cwd=ROOT,capture_output=True,text=True,timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        row=json.loads(p.read_text()) if p.exists() else dict(completed=0,ticks=0,failed_ticks=0,mixture_attempts=0,attempts=0,passes=0,hard_decisions=0,recalls=0,depth_hist=[0]*5,audits=0,missing=0,max_tv=0.,max_bound=0.,seconds=0.,trace=[])
        row.update(status='timeout',in_flight_unmeasured=True)
    else:
        if r.returncode:raise RuntimeError(r.stderr)
        row=json.loads(p.read_text());row['in_flight_unmeasured']=False
    row.update(width=n,seed=seed,family=family,policy=policy,total=LENGTH,watchdog_seconds=time.perf_counter()-t);save(p,row)
    print(n,seed,policy,{k:row[k] for k in ('status','completed','ticks','passes','recalls','audits','missing')},flush=True)

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5])
    else:
        n,seed,family=ROOTS[int(sys.argv[2])]
        with ThreadPoolExecutor(max_workers=4) as ex:list(ex.map(lambda p:evaluate(n,seed,family,p),POLICIES))
