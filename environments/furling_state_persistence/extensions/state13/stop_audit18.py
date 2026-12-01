"""Retrospective single-action audit of predicted stops; never used for policy tuning."""
import json
from pathlib import Path
from voc18 import *
from followup15 import stress
ROOT=Path(__file__).resolve().parent

def audit(row,dataset):
    a=make(row['width']);ticks=0;events=list(stress(row['width'],row['seed'],row['total']))
    for i,e in enumerate(events):
        rem=EPISODE_TICKS-ticks;b,l,attempts,status=decide(a,e,rem,len(events)-i,dataset,row['policy']);ticks+=l.used
        if b is not None:a=b;continue
        assert a.turn==row['completed'] and ticks==row['ticks'] and status=='predicted_stop'
        trials=[]
        for action in ACTIONS:
            if action in {r['action'] for r in attempts}:continue
            if action!='mixture' and not l.remaining():continue
            # Compare independent retries at the original remaining balance.
            # The discarded attempts are offline audit work, not free runtime.
            audit_ledger=Ledger(l.remaining(),mixture_attempts=l.mixture_attempts)
            new,r=propose(a,e,action,audit_ledger);trials.append(r)
        return dict(width=row['width'],seed=row['seed'],policy=row['policy'],turn=i+1,remaining=l.remaining(),untried=trials,feasible=any(r['ok'] for r in trials))
    raise AssertionError('predicted stop did not replay')

if __name__=='__main__':
    data=json.loads((ROOT/'model18.json').read_text())['dataset'];out=[]
    for path in sorted(ROOT.glob('eval_*_voc_*.json')):
        row=json.loads(path.read_text())
        if row.get('stops',{}).get('predicted_stop'):
            out.append(audit(row,data));print(out[-1],flush=True)
    (ROOT/'stop_receipt18.json').write_text(json.dumps(out,indent=2))
