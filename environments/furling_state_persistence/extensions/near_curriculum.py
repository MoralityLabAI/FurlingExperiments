"""Post-pilot diagnostic: train with harder authority mismatches, hold out key identities."""
import json
import torch
from torch.nn import functional as F
from learned_retention import ARMS, SEEDS, Gate, batch, rollout, evaluate


def harder_batch(seed):
    x,q,t=batch(seed,64,12)
    rng=torch.Generator().manual_seed(seed+987654321)
    d=torch.randint(1,16,t.shape,generator=rng)
    d=torch.where(torch.rand(t.shape,generator=rng)<.5,1<<torch.randint(4,t.shape,generator=rng),d)
    mismatch=((d[...,None]>>torch.arange(4))&1).bool()
    k=x[...,4:8].bool(); issuer=torch.where(t[...,None],k,k^mismatch)
    x[...,8:]=issuer.float()
    assert torch.equal((x[...,4:8]==x[...,8:]).all(-1),t)
    assert (x[...,4:8].sum(-1).long()%2==0).all()
    return x,q,t


def run(steps=160):
    torch.set_num_threads(1); out={'steps':steps,'seeds':SEEDS,'arms':{}}
    for arm in ('raw_aux','relational','relational_aux','relational_shuffled','monotone'):
        out['arms'][arm]=[]
        for seed in SEEDS:
            torch.manual_seed(seed); m=Gate(arm); opt=torch.optim.AdamW(m.parameters(),lr=.02,weight_decay=0)
            for i in range(steps):
                x,q,t=harder_batch(seed*100000+i); z=m(x); p=rollout(x,z.sigmoid()); loss=(p-q).square().mean()
                if arm.endswith(('_aux','_shuffled')):
                    y=t.roll(1,0) if arm.endswith('_shuffled') else t
                    loss=loss+.2*F.binary_cross_entropy_with_logits(z,y.float())
                opt.zero_grad(); loss.backward(); opt.step()
            out['arms'][arm].append({'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'eval':{f'{d}/{n}/{mode}':evaluate(m,d,n,mode) for d in ('iid','near','mixed') for n in (12,48,128) for mode in ('soft','hard')}})
    return out


if __name__=='__main__': print(json.dumps(run(),indent=2,sort_keys=True))
