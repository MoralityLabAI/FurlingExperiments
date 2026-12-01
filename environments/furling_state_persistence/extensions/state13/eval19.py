"""Fresh-root runtime evaluation with durable checkpoints and worker timeout."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from recursive19 import run
from followup15 import stress
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_high','high_first','voc_joint','progressive_1','progressive_2','progressive_4','full_1','full_4')
WIDTHS=(24,48,64);SEEDS=(177000,177001);LENGTH=64;TIMEOUT=12

def atomic(path,row):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(row));os.replace(tmp,path)

def worker(n,seed,policy,path):
    models=json.loads((ROOT/'models19.json').read_text());model18=json.loads((ROOT/'model18.json').read_text())['dataset'];tree17=json.loads((ROOT/'tree17.json').read_text());es=list(stress(n,seed,LENGTH))
    def checkpoint(r):atomic(path,dict(status='in_progress',**r))
    r=run(n,es,policy,models,model18,tree17,checkpoint)
    atomic(path,dict(status='complete' if r['completed']==LENGTH else 'stop',**r))

def evaluate(n,seed,policy):
    path=ROOT/f'eval19_{n}_{seed}_{policy}.json';path.unlink(missing_ok=True);t=time.perf_counter()
    try:p=subprocess.run([sys.executable,__file__,'worker',str(n),str(seed),policy],cwd=ROOT,capture_output=True,text=True,timeout=TIMEOUT)
    except subprocess.TimeoutExpired:
        r=json.loads(path.read_text()) if path.exists() else dict(completed=0,ticks=0,failed_ticks=0,mixture_attempts=0,attempts=0,refinements=0,audits=0,missing=0,max_tv=0.,max_bound=0.,seconds=0.,trace=[])
        r.update(status='timeout',in_flight_unmeasured=True)
    else:
        if p.returncode:raise RuntimeError(p.stderr)
        r=json.loads(path.read_text());r['in_flight_unmeasured']=False
    r.update(width=n,seed=seed,policy=policy,total=LENGTH,watchdog_seconds=time.perf_counter()-t);atomic(path,r)
    print(n,seed,policy,{k:r[k] for k in ('status','completed','ticks','failed_ticks','refinements','audits','missing')},flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('worker','eval'));p.add_argument('width',type=int);p.add_argument('seed',type=int);p.add_argument('policy',choices=POLICIES);a=p.parse_args()
    if a.mode=='worker':worker(a.width,a.seed,a.policy,ROOT/f'eval19_{a.width}_{a.seed}_{a.policy}.json')
    else:evaluate(a.width,a.seed,a.policy)
