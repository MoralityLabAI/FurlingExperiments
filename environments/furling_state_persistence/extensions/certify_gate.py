"""Exhaustive gate truth-table certificate, with deterministic retraining."""
import json
import torch
from torch.nn import functional as F
from learned_retention import ARMS, SEEDS, Gate, train, rollout
from near_curriculum import harder_batch


def retrain_hard(arm,seed,steps=160):
    torch.manual_seed(seed); m=Gate(arm); opt=torch.optim.AdamW(m.parameters(),lr=.02,weight_decay=0)
    for i in range(steps):
        x,q,t=harder_batch(seed*100000+i); z=m(x); p=rollout(x,z.sigmoid()); loss=(p-q).square().mean()
        if arm.endswith(('_aux','_shuffled')):
            y=t.roll(1,0) if arm.endswith('_shuffled') else t
            loss=loss+.2*F.binary_cross_entropy_with_logits(z,y.float())
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def certify(m):
    k=torch.arange(16).repeat_interleave(16); a=torch.arange(16).repeat(16)
    x=torch.cat((torch.ones(256,4),((k[:,None]>>torch.arange(4))&1).float(),((a[:,None]>>torch.arange(4))&1).float()),-1)
    t=k==a; g=m(x).sigmoid(); pred=g>=.5
    low=g[t].min().item(); high=g[~t].max().item()
    return {'correct':int((pred==t).sum()),'false_accepts':int((pred&~t).sum()),'false_rejects':int((~pred&t).sum()),'min_trusted':low,'max_untrusted':high,'threshold_margin':min(low-.5,.5-high),'hard_exact':bool((pred==t).all()),'worst_case_suffix_retention_126':(1-high)**126}


def main():
    torch.set_num_threads(1); result={}
    for curriculum in ('original','harder'):
        result[curriculum]={}
        for arm in ARMS:
            if curriculum=='harder' and arm=='raw': continue
            result[curriculum][arm]=[{'seed':seed,**certify(train(arm,seed,160) if curriculum=='original' else retrain_hard(arm,seed))} for seed in SEEDS]
    return result


if __name__=='__main__': print(json.dumps(main(),indent=2,sort_keys=True))
