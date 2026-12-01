"""Fit and replay STATE-17; separate training, diagnostic and fresh test roots."""
import argparse,json,platform
from pathlib import Path
from time import perf_counter
from resource17 import *
from followup15 import stress

ROOT=Path(__file__).resolve().parent

def collect():
    x=[]; y=[]; groups=[]; labels=[]; rows=[]
    for width in (16,32,48):
        for root in range(2):
            seed=172000+root; a=make(width); used=0; sampled=0
            for i,e in enumerate(stress(width,seed,72)):
                rem=EPISODE_TICKS-used
                # Use alternating roll-in orders. Label hard mixture states and
                # every fourth diagram state; always label the terminal failure.
                b,l,attempts=decision(a,e,'medium_first' if root==0 else 'high_first',rem)
                hard=isinstance(a,Mixture) and not attempts[0]['ok']
                if hard or (isinstance(a,Diagram) and i%4==0) or b is None:
                    costs,rs=teacher(a,e,rem)
                    x.append(features(a,e,rem));y.append(costs);groups.append([width,seed]);labels.append({'turn':i+1,'width':width,'seed':seed,'actions':rs,'costs':costs});sampled+=1
                used+=l.used
                if b is None:break
                a=b
            row={'width':width,'seed':seed,'turns':a.turn,'used_ticks':used,'labels':sampled};rows.append(row); print('train',row,flush=True)
    return {'x':x,'y':y,'groups':groups,'labels':labels,'rows':rows}

def fit(data):
    import sklearn
    from sklearn.tree import DecisionTreeRegressor
    # Single frozen fit; inspect training split and do not tune on evaluation.
    t=DecisionTreeRegressor(max_depth=4,min_samples_leaf=4,random_state=17).fit(data['x'],data['y']).tree_
    return {'feature':t.feature.tolist(),'threshold':t.threshold.tolist(),'left':t.children_left.tolist(),'right':t.children_right.tolist(),'value':t.value[:,:,0].tolist(),'sklearn':sklearn.__version__}

def main(phase):
    if phase=='train':
        t=perf_counter();data=collect(); data['elapsed']=perf_counter()-t
        (ROOT/'training17.json').write_text(json.dumps(data,indent=2));tree=fit(data);(ROOT/'tree17.json').write_text(json.dumps(tree,indent=2));print('trained',len(data['x']),len(tree['left']),flush=True);return
    tree=json.loads((ROOT/'tree17.json').read_text());rows=[]
    # Reuse all nine STATE-15 roots diagnostically; independent fresh roots
    # never used in STATE-16 or training. Same stress generator.
    roots=range(170000,170003) if phase=='replay' else range(173000,173002)
    for width in (24,48,64):
        for seed in roots:
            es=list(stress(width,seed,128));row={'width':width,'seed':seed,'arms':{}}
            for policy in ('fixed_medium','fixed_high','escalate','high_first','learned'):
                r=run(width,es,policy,tree);row['arms'][policy]=r
                print(phase,width,seed,policy,{k:r[k] for k in ('completed','ticks','failed_ticks','audits','missing','seconds')},flush=True)
            rows.append(row)
            (ROOT/f'{phase}17.json').write_text(json.dumps({'python':platform.python_version(),'step_ticks':STEP_TICKS,'episode_ticks':EPISODE_TICKS,'tiers':TIERS,'rows':rows},indent=2))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('train','replay','fresh'));main(p.parse_args().phase)
