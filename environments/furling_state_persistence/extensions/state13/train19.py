"""Train a shared-weight value scorer with horizon-aligned or same-target losses."""
import json, argparse
from pathlib import Path
import torch
from torch import nn
from recursive19 import HORIZON,GAMMA,norm_features,infer
ROOT=Path(__file__).resolve().parent
DEPTHS=(1,2,3,4)
ARMS=('progressive','full')
SEED=19

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.inp=nn.Linear(16,32);self.block=nn.Linear(32,32);self.out=nn.Linear(32,6)
    def forward(self,x):
        h=self.inp(x).tanh();out=[]
        for _ in DEPTHS:
            h=h+.5*self.block(h).tanh();out.append(self.out(h))
        return torch.stack(out,dim=1)

def tensors(rows):
    x=[];y=[]
    for r in rows:
        for h in range(1,HORIZON+1):
            x.append(norm_features(r['x'])+[h/HORIZON]);v=[]
            for d in DEPTHS:
                k=min(h,2**(d-1));v.append([a['q'][k-1]/sum(GAMMA**i for i in range(k)) for a in r['actions']])
            y.append(v)
    return torch.tensor(x,dtype=torch.float32),torch.tensor(y,dtype=torch.float32)

def fit(rows,arm,seed=SEED,steps=500):
    torch.manual_seed(seed);m=Net();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01);x,y=tensors(rows)
    if arm=='full':y=y[:,3:4,:].expand_as(y)
    for _ in range(steps):
        pred=m(x);loss=(pred-y).square().mean();opt.zero_grad();loss.backward();opt.step()
    return m

def export(m):return {k:v.detach().tolist() for k,v in m.state_dict().items()}

def diagnostics(m,rows):
    x,y=tensors(rows);x=x[7::8];y=y[7::8];pred=m(x).detach();target=y[:,3,:];out={}
    for d in DEPTHS:
        score=pred[:,d-1];j=score.argmax(-1);q=target.gather(1,j[:,None]).squeeze(1);best=target.max(-1).values
        out[str(d)]=dict(mse=float((score-target).square().mean()),regret=float((best-q).mean()),near_optimal=float(((best-q)<.01).float().mean()),mae=float((score-target).abs().mean()))
    # Export equivalence on real rows, including every depth.
    net=export(m)
    for i,r in enumerate(rows[:5]):
        for d in DEPTHS:
            got=torch.tensor(infer(net,r['x'],d,HORIZON));assert torch.allclose(got,pred[i,d-1],atol=1e-5)
    return out

def main():
    torch.set_num_threads(1);paths=sorted(ROOT.glob('data_*.json'));receipts=[json.loads(p.read_text()) for p in paths]
    rows=[r for rec in receipts if rec.get('complete') for r in rec['rows']]
    assert rows and len({r['seed'] for r in rows})>=2
    out=dict(roots=[{k:v for k,v in r.items() if k!='rows'} for r in receipts],rows=len(rows),action_labels=6*len(rows),prefix_labels=48*len(rows),parameters=sum(p.numel() for p in Net().parameters()),steps=500,seed=SEED,folds=[])
    # Complete first actions with varying continuation lengths; count preference changes.
    successful=[a for r in rows for a in r['actions'] if a['steps'][0]['ok']]
    out['successful_first_actions']=len(successful);out['continuation_counts']={str(k):sum(sum(s['ok'] for s in a['steps'])==k for a in successful) for k in range(1,9)}
    out['horizon_preference_changes']=sum(max(range(6),key=lambda j:r['actions'][j]['q'][0])!=max(range(6),key=lambda j:r['actions'][j]['q'][-1]) for r in rows)
    for seed in sorted({r['seed'] for r in rows}):
        train=[r for r in rows if r['seed']!=seed];test=[r for r in rows if r['seed']==seed];rec=dict(held_seed=seed,train=len(train),test=len(test),arms={})
        for arm in ARMS:rec['arms'][arm]=diagnostics(fit(train,arm),test)
        out['folds'].append(rec)
    models={a:export(fit(rows,a)) for a in ARMS};(ROOT/'models19.json').write_text(json.dumps(models,separators=(',',':')))
    (ROOT/'fit19.json').write_text(json.dumps(out,indent=2));print(json.dumps(out,indent=2))
if __name__=='__main__':main()
