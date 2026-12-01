"""Collect offline continuations, then test frozen value-of-computation policy."""
import argparse,json,os,subprocess,sys,time
from pathlib import Path
from voc18 import *
from followup15 import stress
ROOT=Path(__file__).resolve().parent
POLICIES=('fixed_high','escalate','learned','voc_myopic','voc_joint','voc_unconditioned')
WIDTHS=(24,48,64); SEEDS=(175000,175001); LENGTH=64; TIMEOUT=8

def atomic(path,x):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(x));os.replace(temp,path)

def train():
    dataset=[];rows=[]
    for n in (16,32,48):
        for seed in (174000,174001):
            a=make(n);es=list(stress(n,seed,56));used=0;count=0
            for i,e in enumerate(es):
                rem=EPISODE_TICKS-used;b,l,rs=old_decision(a,e,'fixed_high' if seed%2==0 else 'medium_first',rem)
                if (isinstance(a,Mixture) and not rs[0]['ok']) or (isinstance(a,Diagram) and i%4==0) or b is None:
                    if i+2<len(es):
                        dataset.append(dict(x=features(a,e,rem),actions=labels(a,es[i:i+3],rem),width=n,seed=seed,turn=i+1));count+=1
                used+=l.used
                if b is None:break
                a=b
            rows.append(dict(width=n,seed=seed,completed=a.turn,states=count));print('train',rows[-1],flush=True)
            atomic(ROOT/'model18.json',dict(rows=rows,dataset=dataset))
    return dataset

def worker(n,seed,policy,path):
    dataset=json.loads((ROOT/'model18.json').read_text())['dataset'];tree=json.loads((ROOT/'tree17.json').read_text());es=list(stress(n,seed,LENGTH))
    def checkpoint(row):atomic(path,dict(status='in_progress',**row))
    r=run(n,es,policy,dataset,tree,checkpoint=checkpoint)
    atomic(path,dict(status='complete' if r['completed']==LENGTH else 'stop',**r))

def evaluate(n,seed,policy):
    path=ROOT/f'eval_{n}_{seed}_{policy}.json';path.unlink(missing_ok=True);t=time.perf_counter()
    try:p=subprocess.run([sys.executable,__file__,'worker','--width',str(n),'--seed',str(seed),'--policy',policy],timeout=TIMEOUT,cwd=ROOT,capture_output=True,text=True)
    except subprocess.TimeoutExpired:
        r=json.loads(path.read_text()) if path.exists() else dict(completed=0,ticks=0,failed_ticks=0,mixture_attempts=0,attempts=0,audits=0,missing=0,max_tv=0.,max_bound=0.,seconds=0.,trace=[],stops={})
        r.update(status='timeout',in_flight_unmeasured=True)
    else:
        if p.returncode:raise RuntimeError(p.stderr)
        r=json.loads(path.read_text());r['in_flight_unmeasured']=False
    r.update(width=n,seed=seed,policy=policy,watchdog_seconds=time.perf_counter()-t,total=LENGTH);atomic(path,r)
    print(n,seed,policy,{k:r[k] for k in ('status','completed','ticks','failed_ticks','audits','missing','seconds','stops')},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('train','eval','worker'));p.add_argument('--width',type=int);p.add_argument('--seed',type=int);p.add_argument('--policy',choices=POLICIES);a=p.parse_args()
    if a.mode=='train':train()
    elif a.mode=='worker':worker(a.width,a.seed,a.policy,ROOT/f'eval_{a.width}_{a.seed}_{a.policy}.json')
    else:
        for n in WIDTHS:
            for seed in SEEDS:
                for policy in POLICIES:evaluate(n,seed,policy)
