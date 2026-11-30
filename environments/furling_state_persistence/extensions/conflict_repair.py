"""Post-pilot diagnostic: full-table local supervision and conflict balancing."""
import argparse, itertools, json, sys
import torch
from torch import nn
from torch.nn import functional as F
from joint_state import Model, BITS, TARGET, M, S, ORACLE, SEEDS, batch, roll, certificate, evaluate

class BitModel(Model):
    def __init__(self):
        super().__init__()
        self.candidate=nn.Sequential(nn.Linear(15,64),nn.Tanh(),nn.Linear(64,4))
    def table_logits(self):
        s=BITS[None,None,:,:].expand(3,15,15,4)
        m=BITS[None,:,None,:].expand(3,15,15,4)
        o=torch.eye(3)[:,None,None,:].expand(3,15,15,3)
        # A normalized exponential family over nonempty subsets.
        return self.candidate(torch.cat((s,m,s*m,o),-1))@BITS.T

def fit(arm,seed,steps):
    torch.manual_seed(seed); m=(BitModel if arm=='bit' else Model)()
    opt=torch.optim.AdamW(m.parameters(),lr=.008,weight_decay=0)
    weights=torch.ones_like(TARGET,dtype=torch.float32)
    weights[1][(M[1]&S[1])==0]=5.
    for i in range(steps):
        x,op,mask,r,t=batch(seed*100000+i,32,12); q=roll(ORACLE,r*t,op,mask)
        logits=m.table_logits(); z=m.gate_logits(x); p=roll(logits.softmax(-1),r*z.sigmoid(),op,mask)
        local=F.cross_entropy(logits.reshape(-1,15),TARGET.reshape(-1),reduction='none').reshape_as(weights)
        loss=-(q*p.clamp_min(1e-8).log()).sum(-1).mean()+.75*(local*weights).sum()/weights.sum()+.25*F.binary_cross_entropy_with_logits(z,t.float())
        opt.zero_grad(); loss.backward(); opt.step()
    return m

def main(steps=320):
    torch.set_num_threads(1); out={'steps':steps,'seeds':SEEDS,'arms':{}}
    for arm in ('flat','bit'):
        rows=[]
        for seed in SEEDS:
            m=fit(arm,seed,steps)
            row={'seed':seed,'parameters':sum(v.numel() for v in m.parameters()),'certificate':certificate(m),'eval':{}}
            for domain,n,paired,mode in itertools.product(('near','mixed'),(12,48,128),(False,True),('soft','hard','oracle_gate','oracle_candidate')):
                row['eval'][f'{domain}/{n}/{"paired" if paired else "stream"}/{mode}']=evaluate(m,domain,n,paired,mode)
            rows.append(row)
            print(arm,seed,row['certificate'],flush=True,file=sys.stderr)
        out['arms'][arm]=rows
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=320); args=ap.parse_args(); print(json.dumps(main(args.steps),indent=2,sort_keys=True))
