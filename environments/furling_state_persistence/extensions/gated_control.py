"""Post-pilot transition-structured positive control for the null pilot."""
import json
import torch
from torch import nn
from toy_mechanistic import Tracker, data, evaluate, mechanism


class GatedTracker(Tracker):
    def forward(self,x):
        h=x.new_zeros(len(x),self.width); hs=[]
        for event in x.unbind(1):
            candidate=torch.tanh(self.inp(event)+self.rec(h))
            for d in range(2): candidate=candidate+.25*torch.tanh(self.blocks[0](candidate))
            h=torch.where(event[:,-1,None].bool(),candidate,h); hs.append(h)
        h=torch.stack(hs,dim=1); return self.out(h),h


def run():
    torch.set_num_threads(1); results={}
    for name,cls,long_gap in [('hard_gate',GatedTracker,False),('tied_long_gap',Tracker,True)]:
        rows=[]
        for seed in (11,29,47):
            torch.manual_seed(seed); m=cls(True); opt=torch.optim.AdamW(m.parameters(),lr=.003)
            for i in range(100):
                x,q=data(100000*seed+i,32 if long_gap else 64,12,paired=long_gap)
                logits,_=m(x); loss=-(q*logits.log_softmax(-1)).sum(-1).mean()
                opt.zero_grad(); loss.backward(); opt.step()
            rows.append({'seed':seed,'eval':evaluate(m),'mechanism':mechanism(m,seed)})
        results[name]=rows
    return results


if __name__=='__main__': print(json.dumps(run(),indent=2,sort_keys=True))
