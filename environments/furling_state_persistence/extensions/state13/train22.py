"""Matched residual scorers with acquired, masked or permuted diagnostics."""
import json, random, statistics
from pathlib import Path
import torch
from torch import nn
from refine21 import inputs,base_scores,correct,rank
from probe22 import payload
ROOT=Path(__file__).resolve().parent
ARMS=('evidence','blind','shuffled')
SEEDS=(11,29,47)
DEPTHS=(1,2)
PRICE=.003


def load(split):return json.loads((ROOT/f'data22_{split}.json').read_text())


def rows_for(data,base,arm,augment=False,seed=11):
    rows=[];rng=random.Random(seed)
    for group,states in data.items():
        # Permute whole diagnostic packets within width and fixture family.
        perm=list(range(len(states)))
        if arm=='shuffled':
            for key in sorted({(r['width'],r['group']) for r in states}):
                idx=[i for i,r in enumerate(states) if (r['width'],r['group'])==key];other=idx.copy();rng.shuffle(other)
                for i,j in zip(idx,other):perm[i]=j
        for i,r in enumerate(states):
            diag=states[perm[i]]['diag'] if arm!='blind' else [[0.]*9,[0.]*7]
            for h in sorted({1,min(2,r['horizon']),r['horizon']}) if augment else [r['horizon']]:
                x=inputs(r['x'],h,r['eligible']);target=[a['q'][h-1] for a in r['actions']]
                rows.append(dict(group=group,root=r['seed'],width=r['width'],x=x,q0=base_scores(base,r['x'],h),diag=diag,target=target,reads=r['reads'],h=h))
    return rows


class Net(nn.Module):
    def __init__(self):super().__init__();self.inp=nn.Linear(46,32);self.out=nn.Linear(32,6)
    def forward(self,x,q):return self.out(self.inp(torch.cat((x,q),-1)).tanh())


def fit(rows,seed,steps=400):
    torch.manual_seed(seed);m=Net();opt=torch.optim.AdamW(m.parameters(),lr=.003,weight_decay=.01)
    q0=torch.tensor([r['q0'] for r in rows]);y=torch.tensor([r['target'] for r in rows]);reg=y.max(-1,keepdim=True).values-y
    x=[torch.tensor([payload(r['x'],r['diag'],stage) for r in rows]) for stage in DEPTHS]
    for _ in range(steps):
        q=q0;loss=0.
        for z in x:
            prev=q.detach();q=prev+m(z,prev);loss+=((q-y).square().mean()+.2*(q.div(.1).softmax(-1)*reg).sum(-1).mean())/2
        opt.zero_grad();loss.backward();opt.step()
    return {k:v.detach().tolist() for k,v in m.state_dict().items()}


def measure(rows,model=None):
    out={}
    for r in rows:
        q=r['q0'];qs=[q]
        if model:
            for stage in DEPTHS:q=correct(model,payload(r['x'],r['diag'],stage),q,'residual');qs.append(q)
        for i,q in enumerate(qs):
            y=r['target'];j=max(range(6),key=lambda j:(q[j],-j));out.setdefault(str(i),[]).append((max(y)-y[j],sum((p-t)**2 for p,t in zip(q,y))/6,j))
    return {d:dict(regret=statistics.mean(v[0] for v in a),mse=statistics.mean(v[1] for v in a),net_regret=statistics.mean(v[0] for v in a)+PRICE*(1+int(d)),actions=[v[2] for v in a]) for d,a in out.items()}


def main():
    torch.set_num_threads(1);base=json.loads((ROOT/'models19.json').read_text())['progressive'];data={s:load(s) for s in ('train','validation','test')};models={};out={}
    for arm in ARMS:
        models[arm]={};out[arm]={}
        for seed in SEEDS:
            train=rows_for(data['train'],base,arm,True,seed);m=fit(train,seed);models[arm][str(seed)]=m;out[arm][str(seed)]={}
            for split in ('validation','test'):
                rows=rows_for(data[split],base,arm,False,seed+100);out[arm][str(seed)][split]={g:measure([r for r in rows if r['group']==g],m) for g in ('archive','paired')}
            print(arm,seed,'fit',len(train),flush=True)
    (ROOT/'models22.json').write_text(json.dumps(models,separators=(',',':')));(ROOT/'fit22.json').write_text(json.dumps(out,indent=2));print('parameters',sum(p.numel() for p in Net().parameters()))
if __name__=='__main__':main()
