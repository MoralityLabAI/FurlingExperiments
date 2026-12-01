"""CPU synthetic recurrent tracker; not a live LLM, VPD, or BPD run."""
import json
import torch
from torch import nn
from torch.nn import functional as F


def data(seed,batch,n,paired=False):
    g=torch.Generator().manual_seed(seed)
    masks=torch.randint(1,16,(batch,n),generator=g)
    trust=torch.rand(batch,n,generator=g)<.25; trust[:,0]=True
    if paired:
        trust[:,1:]=False; at=n//3; masks[:,at]=masks[:,0]%15+1
        masks=torch.cat((masks,masks)); trust=torch.cat((trust,trust)); trust[batch:,at]=True
    bits=((masks.unsqueeze(-1)>>torch.arange(4))&1).float()
    x=torch.cat((bits,trust.float().unsqueeze(-1)),dim=-1)
    state=torch.ones(len(x),4); ys=[]
    for i in range(n):
        state=torch.where(trust[:,i,None],bits[:,i],state); ys.append(state/state.sum(-1,keepdim=True))
    return x,torch.stack(ys,dim=1)


class Tracker(nn.Module):
    def __init__(self,tied,width=32):
        super().__init__(); self.width=width; self.tied=tied
        self.inp=nn.Linear(5,width); self.rec=nn.Linear(width,width,bias=False)
        self.blocks=nn.ModuleList(nn.Linear(width,width) for _ in range(1 if tied else 2)); self.out=nn.Linear(width,4)

    def forward(self,x):
        h=x.new_zeros(len(x),self.width); hs=[]
        for event in x.unbind(1):
            h=torch.tanh(self.inp(event)+self.rec(h))
            for d in range(2): h=h+.25*torch.tanh(self.blocks[0 if self.tied else d](h))
            hs.append(h)
        h=torch.stack(hs,dim=1); return self.out(h),h


def quality(p,q): return 1-(p-q).square().sum(-1)/2


def train(seed,tied,aux,steps):
    torch.manual_seed(seed); m=Tracker(tied); opt=torch.optim.AdamW(m.parameters(),lr=.003)
    for i in range(steps):
        x,q=data(100000*seed+i,64,12); logits,h=m(x)
        loss=-(q*logits.log_softmax(-1)).sum(-1).mean(); target=(q>0).float()
        if aux=='shuffled': target=target.roll(1,0)
        if aux!='none': loss=loss+.2*F.binary_cross_entropy_with_logits(h[...,:4],target)
        opt.zero_grad(); loss.backward(); opt.step()
    return m


@torch.no_grad()
def evaluate(m):
    out={}
    for n in (12,24,48):
        x,q=data(900000+n,256,n,True); logits,_=m(x); p=logits.softmax(-1)[:,-1]; q=q[:,-1]
        a,b=p.chunk(2); qa,qb=q.chunk(2)
        out[str(n)]={'belief_score':quality(p,q).mean().item(),'paired_shift':(1-((b-a)-(qb-qa)).abs().sum(-1)/4).mean().item()}
    return out


def ridge(x,y):
    x=torch.cat((x,torch.ones(len(x),1)),1)
    return torch.linalg.solve(x.T@x+.1*torch.eye(x.shape[1]),x.T@y)


def pred(x,w): return x@w[:-1]+w[-1]


def r2(p,q): return (1-(p-q).square().sum()/(q-q.mean(0)).square().sum()).item()


@torch.no_grad()
def mechanism(m,seed):
    x,q=data(800000,512,12); _,h=m(x); hd=h.flatten(0,1); yd=q.flatten(0,1)
    w=ridge(hd,yd); g=torch.Generator().manual_seed(seed); null=ridge(hd,yd[torch.randperm(len(yd),generator=g)])
    u,q=data(800001,256,48,True); _,z=m(u); z=z[:,-1]; q=q[:,-1]; a,b=z.chunk(2); _,qb=q.chunk(2); delta=b-a
    bases=torch.linalg.svd(w[:-1],full_matrices=False).U
    out={'heldout_probe_r2':r2(pred(z,w),q),'shuffled_probe_r2':r2(pred(z,null),q),
         'latest_mention_r2':r2(u[:,-1,:4]/u[:,-1,:4].sum(-1,keepdim=True),q),'patches':{}}
    def patch_score(d): return quality(m.out(a+d).softmax(-1),qb).mean().item()
    out['base_target_score']=patch_score(torch.zeros_like(delta)); out['full_swap_score']=patch_score(delta)
    for rank in (1,2,3):
        v=bases[:,:rank]; d=(delta@v)@v.T; controls=[]
        for _ in range(16):
            rv=torch.linalg.qr(torch.randn(m.width,rank,generator=g)).Q; rd=(delta@rv)@rv.T
            rd=rd*d.norm(dim=-1,keepdim=True)/rd.norm(dim=-1,keepdim=True).clamp_min(1e-12); controls.append(patch_score(rd))
        out['patches'][str(rank)]={'probe_subspace':patch_score(d),'random_equal_norm_mean':sum(controls)/len(controls)}
    return out


def sae_trial(m,seed,steps=120):
    with torch.no_grad():
        x,_=data(810000,256,12); _,h=m(x); train_h=h.flatten(0,1)
        x,_=data(810001,128,48,True); _,h=m(x); eval_h=h[:,-1]
    center=train_h.mean(0); train_h=train_h-center; eval_h=eval_h-center
    torch.manual_seed(seed); enc=nn.Linear(m.width,64); dec=nn.Linear(64,m.width,bias=False)
    opt=torch.optim.AdamW(list(enc.parameters())+list(dec.parameters()),lr=.003)
    def code(x):
        v=enc(x).relu(); val,idx=v.topk(8,dim=-1); return torch.zeros_like(v).scatter(-1,idx,val)
    for _ in range(steps):
        h=train_h[torch.randint(len(train_h),(128,))]; z=code(h); loss=F.mse_loss(dec(z),h)
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad(): dec.weight.copy_(F.normalize(dec.weight,dim=0))
    with torch.no_grad():
        z=code(eval_h); rec=dec(z)
        return F.normalize(dec.weight.T,dim=-1),z,{'heldout_ev':r2(rec,eval_h),'active_features':int((z>0).any(0).sum())}


def sae_stability(m):
    trials=[sae_trial(m,s) for s in (13,37,73)]; edges=[]
    for i,j in ((0,1),(0,2),(1,2)):
        a,x,_=trials[i]; b,y,_=trials[j]; sim=a@b.T; best=sim.argmax(1); back=sim.argmax(0)
        xc=F.normalize((x-x.mean(0)).T,dim=1); yc=F.normalize((y-y.mean(0)).T,dim=1); corr=xc@yc.T
        edges.append(sum(int(back[k]==l and sim[l,k]>=.8 and corr[l,k]>=.7) for l,k in enumerate(best)))
    return {'seeds':[t[2] for t in trials],'mutual_pairs_cosine08_corr07':edges,'claim':'toy reconstruction stability only'}


def main(steps=100,seeds=(11,29,47)):
    torch.set_num_threads(1)
    result={'steps':steps,'batch':64,'train_length':12,'seeds':list(seeds),'arms':{},'scope':'synthetic structured events; not a live LLM, VPD, or BPD run'}
    for name,tied,aux in [('tied',True,'none'),('untied',False,'none'),('aux',True,'aligned'),('shuffled_aux',True,'shuffled')]:
        runs=[]
        for seed in seeds:
            m=train(seed,tied,aux,steps); row={'seed':seed,'parameters':sum(p.numel() for p in m.parameters()),'eval':evaluate(m)}
            if name=='tied':
                row['mechanism']=mechanism(m,seed)
                if seed==seeds[0]: row['sae']=sae_stability(m)
            runs.append(row)
        result['arms'][name]=runs
    return result


if __name__=='__main__': print(json.dumps(main(),indent=2,sort_keys=True))
