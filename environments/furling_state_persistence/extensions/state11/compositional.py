"""STATE-11: width-shared candidate networks and exhaustive transition checks."""
import json, argparse
import torch
from torch import nn
from torch.nn import functional as F
SEEDS=(11,29,47)
ARMS=('local','count','exists')

def grid(n):
    v=torch.arange(1,2**n)
    s,m,op=torch.cartesian_prod(v,v,torch.arange(3)).T
    return s,m,op

def bits(x,n): return ((x[:,None]>>torch.arange(n))&1).float()

def target(s,m,op):
    overlap=s&m
    return torch.where(op==0,m,torch.where(op==1,torch.where(overlap>0,overlap,s),torch.full_like(s,0)))

def target_bits(s,m,op,n):
    return torch.where((op==2)[:,None],torch.ones(len(s),n),bits(target(s,m,op),n))

class Candidate(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm
        self.net=nn.Sequential(nn.Linear(7,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,s,m,op,n):
        a,b=bits(s,n),bits(m,n); z=a*b
        pooled=z.sum(-1,keepdim=True)
        g=torch.zeros_like(pooled) if self.arm=='local' else pooled/n if self.arm=='count' else (pooled>0).float()
        inp=torch.cat((a[...,None],b[...,None],z[...,None],F.one_hot(op,3).float()[:,None,:].expand(-1,n,-1),g[:,None,:].expand(-1,n,-1)),dim=-1)
        return self.net(inp).squeeze(-1)

def split():
    s,m,op=grid(4)
    hold=(op==1)&((s&m)==0)&((s|m)==15)
    return (s[~hold],m[~hold],op[~hold]),(s[hold],m[hold],op[hold])

@torch.no_grad()
def audit(model,n,subset=None):
    s,m,op=grid(n) if subset is None else subset
    correct=empty=0; counts={k:[0,0] for k in ('replace','intersect','conflict','reset')}; margin=1e9
    for j in range(0,len(s),4096):
        a,b,c=s[j:j+4096],m[j:j+4096],op[j:j+4096]; q=target_bits(a,b,c,n)
        logits=model(a,b,c,n); p=logits>=0; ok=(p==q.bool()).all(-1)
        correct+=int(ok.sum()); empty+=int((~p.any(-1)).sum()); margin=min(margin,float(((2*q-1)*logits).min()))
        for name,sel in [('replace',c==0),('intersect',(c==1)&((a&b)>0)),('conflict',(c==1)&((a&b)==0)),('reset',c==2)]:
            counts[name][0]+=int((ok&sel).sum()); counts[name][1]+=int(sel.sum())
    return {'correct':correct,'total':len(s),'empty_predictions':empty,'by_type':counts,'min_signed_logit':margin}

def fit(arm,seed,steps):
    torch.manual_seed(seed); model=Candidate(arm); optimizer=torch.optim.AdamW(model.parameters(),lr=.01,weight_decay=0)
    train,_=split(); s,m,op=train; q=target_bits(s,m,op,4); rng=torch.Generator().manual_seed(seed+500)
    weights=torch.where((op==1)&((s&m)==0),4.,1.)
    for _ in range(steps):
        idx=torch.multinomial(weights,128,replacement=True,generator=rng); logits=model(s[idx],m[idx],op[idx],4)
        loss=F.binary_cross_entropy_with_logits(logits,q[idx]); optimizer.zero_grad(); loss.backward(); optimizer.step()
    return model

def run(steps=400,save_dir=None):
    torch.set_num_threads(1); train,held=split(); assert len(held[0])==14
    result={'steps':steps,'train_width':4,'train_rows':len(train[0]),'withheld_conflicts':len(held[0]),'seeds':SEEDS,'arms':{}}
    for arm in ARMS:
        result['arms'][arm]=[]
        for seed in SEEDS:
            model=fit(arm,seed,steps)
            row={'seed':seed,'params':sum(p.numel() for p in model.parameters()),'withheld':audit(model,4,held),'widths':{str(n):audit(model,n) for n in (4,6,8)}}
            result['arms'][arm].append(row)
            if save_dir: torch.save(model.state_dict(),f'{save_dir}/candidate_{arm}_{seed}.pt')
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=400); p.add_argument('--save-dir'); a=p.parse_args(); print(json.dumps(run(a.steps,a.save_dir),indent=2))
