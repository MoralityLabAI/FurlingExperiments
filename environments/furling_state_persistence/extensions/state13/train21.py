"""Grouped train/validation/test; masked value regression and ranking loss."""
import json,statistics,hashlib
from pathlib import Path
import torch
from torch import nn
from refine21 import *
ROOT=Path(__file__).resolve().parent
ARMS=('residual','direct')

def load(split):
    out={}
    for name in ('fixtures','challenge','legacy'):
        p=ROOT/f'{name}21_{split}.json';out[name]=json.loads(p.read_text())
    return out

def samples(rows,base,augment=False):
    out=[]
    for r in rows:
        hs=sorted({min(r['horizon'],h) for h in (1,2,4,8)}) if augment else [r['horizon']]
        for h in hs:
            elig=r['eligible'];target=[0.]*6
            for a in r['actions']:target[a['j']]=a['q'][h-1]
            out.append(dict(x=inputs(r['x'],h,elig),q0=base_scores(base,r['x'],h),q4=base_scores(base,r['x'],h,4),target=target,mask=[j in elig for j in range(6)],eligible=elig,root=r['seed'],width=r['width'],row=r))
    return out

class Net(nn.Module):
    def __init__(self):
        super().__init__();self.inp=nn.Linear(29,32);self.out=nn.Linear(32,6)
    def forward(self,x,q):return self.out(self.inp(torch.cat((x,q),-1)).tanh())

def tensors(rows):
    return tuple(torch.tensor([r[k] for r in rows],dtype=torch.bool if k=='mask' else torch.float32) for k in ('x','q0','target','mask'))

def fit(rows,mode,seed,steps=400):
    torch.manual_seed(seed);m=Net();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
    x,q0,y,mask=tensors(rows);best=y.masked_fill(~mask,-1e9).max(-1,keepdim=True).values
    regret=best-y
    for _ in range(steps):
        q=q0;loss=0.
        for d in range(4):
            # Detached previous estimate makes each update a local correction.
            prev=q.detach();z=m(x,prev);q=prev+z if mode=='residual' else z
            mse=((q-y).square()*mask).sum()/mask.sum()
            ranking=(q.masked_fill(~mask,-1e9).div(.1).softmax(-1)*regret).sum(-1).mean()
            loss=loss+(mse+.2*ranking)/4
        opt.zero_grad();loss.backward();opt.step()
    return {k:v.detach().tolist() for k,v in m.state_dict().items()}

def evaluate(rows,base,model=None,mode=None):
    out={}
    for r in rows:
        if model:
            q=r['q0'];pred=[]
            for _ in range(4):q=correct(model,r['x'],q,mode);pred.append(q)
            qs={str(d):pred[d-1] for d in DEPTHS}
        else:qs={'1':r['q0'],'4':r['q4']}
        best=max(r['target'][j] for j in r['eligible'])
        for d,q in qs.items():
            j=rank(q,r['eligible'])[0];reg=best-r['target'][j]
            out.setdefault(d,[]).append((reg,sum((q[k]-r['target'][k])**2 for k in r['eligible'])/len(r['eligible']),j))
    metrics={}
    for d,v in out.items():
        # Frozen base and correction scores use different pass accounting.
        total_passes=(1+int(d)) if model else int(d)
        metrics[d]=dict(regret=statistics.mean(x[0] for x in v),mse=statistics.mean(x[1] for x in v),near_optimal=sum(x[0]<.01 for x in v)/len(v),charged_passes=total_passes,net_regret=statistics.mean(x[0] for x in v)+PASS_PRICE*total_passes)
    if model:
        v,w=out['1'],out['4'];metrics['depth_change']=dict(improved=sum(a[0]>b[0]+1e-9 for a,b in zip(v,w)),degraded=sum(b[0]>a[0]+1e-9 for a,b in zip(v,w)),changed=sum(a[2]!=b[2] for a,b in zip(v,w)))
    return metrics

def main():
    torch.set_num_threads(1);base=json.loads((ROOT/'models19.json').read_text())['progressive'];data={s:load(s) for s in ('train','validation','test')}
    train=samples([r for v in data['train'].values() for r in v],base,True)
    tests={split:{name:samples(rows,base) for name,rows in d.items()} for split,d in data.items() if split!='train'}
    out=dict(parameters=sum(p.numel() for p in Net().parameters()),train_states=sum(map(len,data['train'].values())),derived_training_rows=len(train),seeds=SEEDS,sizes={s:{k:len(v) for k,v in d.items()} for s,d in data.items()},frozen={},fits={});models={}
    for split,d in tests.items():out['frozen'][split]={name:evaluate(rows,base) for name,rows in d.items()}
    for arm in ARMS:
        models[arm]={};out['fits'][arm]={}
        for seed in SEEDS:
            model=fit(train,arm,seed);models[arm][str(seed)]=model;out['fits'][arm][str(seed)]={split:{name:evaluate(rows,base,model,arm) for name,rows in d.items()} for split,d in tests.items()};print(arm,seed,'done',flush=True)
    (ROOT/'models21.json').write_text(json.dumps(models,separators=(',',':')));(ROOT/'fit21.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
