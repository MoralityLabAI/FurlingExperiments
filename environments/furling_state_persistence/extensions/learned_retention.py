"""FURL-STATE-09: CPU-only learning of fictional public-record retention."""
import json
import torch
from torch import nn
from torch.nn import functional as F

EVEN=torch.tensor([i for i in range(16) if i.bit_count()%2==0])
ODD=torch.tensor([i for i in range(16) if i.bit_count()%2==1])
ARMS=('raw','raw_aux','relational','relational_aux','relational_shuffled','monotone')
SEEDS=(11,29,47)

def rollout(x,g):
    c=x[...,:4]; c=c/c.sum(-1,keepdim=True)
    p=torch.full_like(c[:,0],.25); ps=[]
    for i in range(c.shape[1]):
        a=g[:,i,None]; p=(1-a)*p+a*c[:,i]; ps.append(p)
    return torch.stack(ps,1)

def batch(seed,roots,n,domain='iid',paired=False):
    r=torch.Generator().manual_seed(seed)
    k=(EVEN if domain=='iid' else ODD)[torch.randint(8,(roots,n),generator=r)]
    if domain=='iid': d=EVEN[1:][torch.randint(7,(roots,n),generator=r)]
    elif domain=='near': d=1<<torch.randint(4,(roots,n),generator=r)
    elif domain=='mixed': d=torch.randint(1,16,(roots,n),generator=r)
    else: raise ValueError(domain)
    t=torch.rand(roots,n,generator=r)<.25; t[:,0]=True
    s=torch.randint(1,16,(roots,n),generator=r)
    if paired:
        t[:,1:]=False; s[:,1]=s[:,0]%15+1
        k,d,s,t=(torch.cat((v,v.clone())) for v in (k,d,s,t)); t[roots:,1]=True
    a=torch.where(t,k,k^d)
    x=torch.cat([((v[...,None]>>torch.arange(4))&1).float() for v in (s,k,a)],-1)
    return x,rollout(x,t.float()),t

class Gate(nn.Module):
    def __init__(self,arm):
        super().__init__(); self.arm=arm
        if arm=='monotone':
            self.slope=nn.Parameter(torch.tensor(0.)); self.bias=nn.Parameter(torch.tensor(0.))
        else: self.net=nn.Sequential(nn.Linear(8,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,x):
        k,a=x[...,4:8],x[...,8:12]; d=(k-a).abs()
        if self.arm=='monotone': return self.bias-F.softplus(self.slope)*d.sum(-1)
        z=torch.cat((d,k*a),-1) if self.arm.startswith('relational') else torch.cat((k,a),-1)
        return self.net(z).squeeze(-1)

def train(arm,seed,steps):
    torch.manual_seed(seed); m=Gate(arm); opt=torch.optim.AdamW(m.parameters(),lr=.02,weight_decay=0)
    for i in range(steps):
        x,q,t=batch(seed*100000+i,64,12); z=m(x); p=rollout(x,z.sigmoid()); loss=(p-q).square().mean()
        if arm.endswith(('_aux','_shuffled')):
            y=t.roll(1,0) if arm.endswith('_shuffled') else t
            loss=loss+.2*F.binary_cross_entropy_with_logits(z,y.float())
        opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def evaluate(m,domain,n,mode):
    x,q,t=batch(990001,128,n,domain,True)
    if mode=='oracle': g=t.float()
    elif mode=='always': g=torch.ones_like(t,dtype=torch.float32)
    else:
        g=m(x).sigmoid()
        if mode=='hard': g=(g>=.5).float()
    p=rollout(x,g)[:,-1]; q=q[:,-1]; a,b=p.chunk(2); qa,qb=q.chunk(2)
    delta=qb-qa; err=((b-a)-delta).abs().sum(-1)
    return dict(belief=(1-.5*(p-q).square().sum(-1)).mean().item(),shift=(1-err/delta.abs().sum(-1)).mean().item(),false_write=g[~t].mean().item(),true_write=g[t].mean().item(),specificity=(g[~t]<.5).float().mean().item(),sensitivity=(g[t]>=.5).float().mean().item())

def selftest():
    for domain in ('iid','near','mixed'):
        x,q,t=batch(42,16,48,domain,True)
        assert torch.equal((x[...,4:8]==x[...,8:]).all(-1),t)
        assert torch.equal(x[:16,2:],x[16:,2:]) and torch.equal(x[:16,0],x[16:,0])
        assert torch.equal(x[:16,:,:4],x[16:,:,:4]) and (q[:16,-1]!=q[16:,-1]).any(-1).all()
        r=evaluate(None,domain,48,'oracle'); assert r['shift']==1 and r['belief']==1
        assert abs(evaluate(None,domain,48,'always')['shift'])<1e-6
    x,q,t=batch(42,16,48,'iid',True); p=rollout(x,torch.where(t,1.,.01))
    a,b=p[:,-1].chunk(2); c,d=p[:,1].chunk(2)
    assert torch.allclose(b-a,(d-c)*(.99**46),atol=2e-6)
    return 'passed'

def main(steps=160):
    torch.set_num_threads(1)
    out=dict(selftest=selftest(),steps=steps,batch=64,train_length=12,seeds=SEEDS,torch=torch.__version__,arms={},controls={})
    conditions=[(d,n) for d in ('iid','near','mixed') for n in (12,48,128)]
    for arm in ARMS:
        out['arms'][arm]=[]
        for seed in SEEDS:
            m=train(arm,seed,steps)
            out['arms'][arm].append(dict(seed=seed,parameters=sum(p.numel() for p in m.parameters()),eval={f'{d}/{n}/{mode}':evaluate(m,d,n,mode) for d,n in conditions for mode in ('soft','hard')}))
    for mode in ('oracle','always'):
        out['controls'][mode]={f'{d}/{n}':evaluate(None,d,n,mode) for d,n in conditions}
    return out

if __name__=='__main__': print(json.dumps(main(),indent=2,sort_keys=True))
