"""Seed-block held-out calibration of the empirical joint outcome model."""
import json
from pathlib import Path
from voc18 import neighbors, ACTIONS
ROOT=Path(__file__).resolve().parent

def predictions(model,j):
    return tuple(sum(w*y[j][i] for w,y in model) for i in (0,1))

def run(dataset):
    n=conditional=0;acc={k:0. for k in ('local_brier','prior_brier','local_tick_mae','prior_tick_mae','conditioned_brier','unconditioned_brier')}
    for row in dataset:
        train=[r for r in dataset if r['seed']!=row['seed']]
        local=neighbors(train,row['x']);prior=[(1/len(train),r['actions']) for r in train]
        for j,y in enumerate(row['actions']):
            p,t=predictions(local,j);b,c=predictions(prior,j);n+=1
            acc['local_brier']+=(p-y[0])**2;acc['prior_brier']+=(b-y[0])**2
            acc['local_tick_mae']+=abs(t-y[1]);acc['prior_tick_mae']+=abs(c-y[1])
            if y[0]:continue
            # Only a real failure from the held-out row is given to the predictor.
            # This diagnostic uses the category directly as a matching string.
            reason={'capacity':'DD node cap','error':'DD rounding cannot meet node/error budget','work':'DD work cap','conversion':'conversion','mixture':'mixture routes','other':'other'}[y[3]]
            conditioned=neighbors(train,row['x'],[(j,dict(reason=reason,ticks=y[1]))])
            for k,z in enumerate(row['actions']):
                if k==j:continue
                pc,_=predictions(conditioned,k);pu,_=predictions(local,k);conditional+=1
                acc['conditioned_brier']+=(pc-z[0])**2;acc['unconditioned_brier']+=(pu-z[0])**2
    return dict(action_labels=n,conditional_labels=conditional,folds=len({r['seed'] for r in dataset}),metrics={k:v/(conditional if k in ('conditioned_brier','unconditioned_brier') else n) for k,v in acc.items()})

if __name__=='__main__':
    out=run(json.loads((ROOT/'model18.json').read_text())['dataset']);(ROOT/'calibration18.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
