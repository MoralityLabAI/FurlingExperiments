"""Fit advantage over greedy, using only training-root grouped validation."""
import json, statistics
from pathlib import Path
from sklearn.tree import DecisionTreeRegressor
from select25 import predict,relative_features
ROOT=Path(__file__).resolve().parent
THRESHOLDS=(0.,.005,.02,.05,.1,.25,.5,1.,10.)

def train(rows):
    x=[];y=[]
    for r in rows:
        g=next(v for v in r['actions'] if v['action']==r['greedy'])
        for v in r['actions']:
            if v is g:continue
            x.append(relative_features(v['x'],g['x']));y.append(v['value']-g['value'])
    t=DecisionTreeRegressor(max_depth=4,min_samples_leaf=12,random_state=25).fit(x,y).tree_
    return dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=t.value[:,0,0].tolist())

def score(tree,r,threshold):
    g=next(v for v in r['actions'] if v['action']==r['greedy']);alts=[v for v in r['actions'] if v is not g]
    if not alts:return g
    v=max(alts,key=lambda v:(predict(tree,relative_features(v['x'],g['x'])),-r['order'].index(v['action'])))
    return v if predict(tree,relative_features(v['x'],g['x']))>threshold else g

def measure(rows,model):
    vals=[];base=[];best=[];changes=better=worse=0
    for r in rows:
        g=next(v for v in r['actions'] if v['action']==r['greedy']);v=score(model['tree'],r,model['threshold']);b=max(z['value'] for z in r['actions']);vals.append(v['value']);base.append(g['value']);best.append(b);changes+=v is not g;better+=v['value']>g['value']+1e-10;worse+=v['value']<g['value']-1e-10
    return dict(states=len(rows),greedy_regret=statistics.mean(b-g for b,g in zip(best,base)),guarded_regret=statistics.mean(b-v for b,v in zip(best,vals)),changes=changes,better=better,worse=worse)

def main():
    rows=[r for e in json.loads((ROOT/'collect25_train.json').read_text()) for r in e['labels']]
    roots=sorted({r['seed'] for r in rows});cv=[]
    for i in range(3):
        hold=set(roots[i::3]);t=train([r for r in rows if r['seed'] not in hold]);test=[r for r in rows if r['seed'] in hold]
        cv.extend((t,r) for r in test)
    # Select by out-of-fold average realized advantage; ties prefer stricter.
    perf={h:statistics.mean(score(t,r,h)['value']-next(v['value'] for v in r['actions'] if v['action']==r['greedy']) for t,r in cv) for h in THRESHOLDS}
    threshold=max(THRESHOLDS,key=lambda h:(perf[h],h));model=dict(tree=train(rows),threshold=threshold)
    (ROOT/'guard25.json').write_text(json.dumps(model));(ROOT/'guard_cv25.json').write_text(json.dumps(dict(cv=perf,threshold=threshold,train=measure(rows,model)),indent=2));print(threshold,perf)
if __name__=='__main__':main()
