"""Learn acceptance probabilities from simulated Bernoulli observations."""
import json,argparse
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from compositional import SEEDS

# Each independent record's latent acceptance rate is sampled from Beta(2,3).
# The evidence consists of k positive outcomes in n prior observations; y is a new outcome.
def sample(seed,b,nlo,nhi):
    rng=np.random.default_rng(seed); n=rng.integers(nlo,nhi+1,b); latent=rng.beta(2,3,b); k=rng.binomial(n,latent); y=rng.binomial(1,latent)
    return tuple(torch.tensor(x,dtype=torch.float32) for x in (k,n,y,(k+2)/(n+5)))

class Raw(nn.Module):
    def __init__(self): super().__init__(); self.net=nn.Sequential(nn.Linear(2,32),nn.Tanh(),nn.Linear(32,1))
    def forward(self,k,n): return self.net(torch.stack((k/8,n/8),-1)).squeeze(-1).sigmoid()

class Structured(nn.Module):
    def __init__(self): super().__init__(); self.log_ab=nn.Parameter(torch.zeros(2))
    def forward(self,k,n):
        a,b=self.log_ab.exp(); return (k+a)/(n+a+b)

def fit(arm,seed,steps=400):
    torch.manual_seed(seed); m=Raw() if arm=='raw' else Structured(); opt=torch.optim.AdamW(m.parameters(),lr=.015,weight_decay=0)
    for i in range(steps):
        k,n,y,_=sample(seed*100000+i,256,1,8); p=m(k,n); loss=F.binary_cross_entropy(p,y); opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def measure(m,arm,k,n,y,q):
    if arm=='oracle': p=q
    elif arm=='mle': p=torch.where(n>0,k/n.clamp_min(1),torch.full_like(k,.5))
    elif arm=='constant': p=torch.full_like(k,.4)
    else: p=m(k,n)
    # Brier regret vs the posterior predictive, excluding irreducible outcome noise.
    return {'posterior_mse':float((p-q).square().mean()),'brier':float((p-y).square().mean()),'mae':float((p-q).abs().mean()),'max_error':float((p-q).abs().max())}

def main(steps=400,save_dir=None):
    torch.set_num_threads(1); ranges={'zero':(0,0),'train_range':(1,8),'medium':(9,32),'long':(33,128)}
    tests={k:sample(910000+i,20000,*v) for i,(k,v) in enumerate(ranges.items())}; out={'steps':steps,'batch':256,'train_n':[1,8],'test_samples_per_range':20000,'seeds':SEEDS,'arms':{}}
    for arm in ('raw','structured'):
        rows=[]
        for seed in SEEDS:
            m=fit(arm,seed,steps); row={'seed':seed,'params':sum(p.numel() for p in m.parameters()),'test':{k:measure(m,arm,*v) for k,v in tests.items()}}
            if arm=='structured': row['learned_pseudocounts']=m.log_ab.detach().exp().tolist()
            if save_dir: torch.save(m.state_dict(),f'{save_dir}/uncertainty_{arm}_{seed}.pt')
            rows.append(row)
        out['arms'][arm]=rows
    out['controls']={a:{k:measure(None,a,*v) for k,v in tests.items()} for a in ('oracle','mle','constant')}
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--steps',type=int,default=400); p.add_argument('--save-dir'); a=p.parse_args(); print(json.dumps(main(a.steps,a.save_dir),indent=2))
