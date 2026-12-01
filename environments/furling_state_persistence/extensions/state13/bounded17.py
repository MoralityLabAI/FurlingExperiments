"""Fresh roots with isolated wall-clock watchdog and durable checkpoints."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from resource17 import run,STEP_TICKS,EPISODE_TICKS,TIERS
from followup15 import stress
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_medium','fixed_high','escalate','learned')
LENGTH=64
TIMEOUT=6.0
AUDIT_CAP=4096

def atomic(path,row):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(row));os.replace(temp,path)

def worker(width,seed,policy,path):
    tree=json.loads((ROOT/'tree17.json').read_text());es=list(stress(width,seed,LENGTH))
    def checkpoint(row): atomic(path,{'status':'in_progress',**row})
    r=run(width,es,policy,tree,checkpoint=checkpoint,audit_cap=AUDIT_CAP)
    atomic(path,{'status':'completed' if r['completed']==LENGTH else 'resource_stop',**r})

def evaluate(width,seed,policy):
    path=ROOT/f'fresh_{width}_{seed}_{policy}.json'
    if path.exists():path.unlink()
    start=time.perf_counter()
    try:
        p=subprocess.run([sys.executable,__file__,'--worker','--width',str(width),'--seed',str(seed),'--policy',policy],cwd=ROOT,timeout=TIMEOUT,capture_output=True,text=True)
    except subprocess.TimeoutExpired:
        r=json.loads(path.read_text()) if path.exists() else {'completed':0,'ticks':0,'failed_ticks':0,'audits':0,'missing':0,'max_tv':0.,'max_bound':0.,'seconds':0.,'mixture_attempts':0,'attempts':0,'failed_attempts':0,'trace':[],'routes':{}}
        r.update(status='worker_timeout',in_flight_work_unmeasured=True)
    else:
        if p.returncode!=0:raise RuntimeError(p.stderr)
        r=json.loads(path.read_text());assert r['status'] in ('completed','resource_stop')
        r['in_flight_work_unmeasured']=False
    r.update(width=width,seed=seed,policy=policy,total=LENGTH,watchdog_elapsed=time.perf_counter()-start)
    atomic(path,r); print({k:r[k] for k in ('width','seed','policy','status','completed','ticks','failed_ticks','audits','missing','watchdog_elapsed')},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--worker',action='store_true');p.add_argument('--width',type=int,required=True);p.add_argument('--seed',type=int,required=True);p.add_argument('--policy',choices=POLICIES,required=True);a=p.parse_args()
    if a.worker:worker(a.width,a.seed,a.policy,ROOT/f'fresh_{a.width}_{a.seed}_{a.policy}.json')
    else:evaluate(a.width,a.seed,a.policy)
