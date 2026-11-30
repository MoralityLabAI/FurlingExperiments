"""FURL-STATE-10: uncertain fictional public records, CPU toy experiment."""
import itertools, json, argparse, sys
import torch
from torch import nn
from torch.nn import functional as F
SEEDS=(11,29,47)
ARMS=('marginal','state','joint_aux','shuffled_aux')
MASKS=torch.arange(1,16)
BITS=((MASKS[:,None]>>torch.arange(4))&1).float()
PROJ=BITS/BITS.sum(-1,keepdim=True)
EVEN=torch.tensor([i for i in range(16) if i.bit_count()%2==0])
ODD=torch.tensor([i for i in range(16) if i.bit_count()%2==1])
S=MASKS[None,None,:].expand(3,15,15)
M=MASKS[None,:,None].expand(3,15,15)
# Replace; intersect (empty intersection preserves old state); reset.
TARGET=torch.stack((M[0],torch.where((M[1]&S[1])>0,M[1]&S[1],S[1]),torch.full_like(S[2],15)))-1
ORACLE=F.one_hot(TARGET,15).float()

def batch(seed,n,b,domain='train',paired=False):
    rng=torch.Generator().manual_seed(seed)
    key=(EVEN if domain=='train' else ODD)[torch.randint(8,(b,n),generator=rng)]
    equal=torch.rand(b,n,generator=rng)<.5; equal[:,0]=True
    delta=torch.randint(1,16,(b,n),generator=rng)
    if domain=='near': delta=1<<torch.randint(4,(b,n),generator=rng)
    presented=torch.where(equal,key,key^delta)
    op=torch.randint(3,(b,n),generator=rng); op[:,0]=0
    mask=torch.randint(15,(b,n),generator=rng)
    levels=torch.tensor([0.,.25,.5,.75,1.]) if domain=='train' else torch.tensor([.125,.375,.625,.875,1.])
    r=levels[torch.randint(len(levels),(b,n),generator=rng)]; r[:,0]=1.
    if paired:
        op[:,1]=0; mask[:,1]=(mask[:,0]+1)%15; r[:,1]=.875
        equal[:,1:]=False; presented[:,1:]=key[:,1:]^delta[:,1:]
        key,presented,op,mask,r,equal=[torch.cat((a,a.clone())) for a in (key,presented,op,mask,r,equal)]
        equal[b:,1]=True; presented[b:,1]=key[b:,1]
    x=torch.cat([((v[...,None]>>torch.arange(4))&1).float() for v in (key,presented)],-1)
    return x,op,mask,r,equal

def roll(table,g,op,mask):
    p=F.one_hot(torch.full((op.shape[0],),14),15).float(); hist=[]
    for i in range(op.shape[1]):
        c=(p[:,None,:]@table[op[:,i],mask[:,i]]).squeeze(1)
        a=g[:,i,None]; p=(1-a)*p+a*c; hist.append(p)
    return torch.stack(hist,1)

class Model(nn.Module):
    def __init__(self):
        super().__init__(); self.gate=nn.Sequential(nn.Linear(8,24),nn.Tanh(),nn.Linear(24,1)); self.candidate=nn.Sequential(nn.Linear(11,64),nn.Tanh(),nn.Linear(64,15))
    def gate_logits(self,x):
        k,a=x[...,:4],x[...,4:]; return self.gate(torch.cat(((k-a).abs(),k*a),-1)).squeeze(-1)
    def table_logits(self):
        state=BITS[None,None,:,:].expand(3,15,15,4); mask=BITS[None,:,None,:].expand(3,15,15,4); op=torch.eye(3)[:,None,None,:].expand(3,15,15,3)
        return self.candidate(torch.cat((state,mask,op),-1))

def train(arm,seed,steps):
    torch.manual_seed(seed); m=Model(); opt=torch.optim.AdamW(m.parameters(),lr=.008,weight_decay=0)
    for i in range(steps):
        x,op,mask,r,t=batch(seed*100000+i,32,12); q=roll(ORACLE,r*t,op,mask)
        logits=m.table_logits(); z=m.gate_logits(x); p=roll(logits.softmax(-1),r*z.sigmoid(),op,mask)
        target=q@PROJ if arm=='marginal' else q; pred=p@PROJ if arm=='marginal' else p
        loss=-(target*pred.clamp_min(1e-8).log()).sum(-1).mean()
        if arm in ('joint_aux','shuffled_aux'):
            gt=TARGET[op,mask]; truth=t.float()
            if arm=='shuffled_aux': gt=gt.roll(1,0); truth=truth.roll(1,0)
            loss=loss+.25*F.cross_entropy(logits[op,mask].reshape(-1,15),gt.reshape(-1))+.25*F.binary_cross_entropy_with_logits(z,truth)
        opt.zero_grad(); loss.backward(); opt.step()
    return m

@torch.no_grad()
def certificate(m):
    k=torch.arange(16).repeat_interleave(16); a=torch.arange(16).repeat(16)
    x=torch.cat([((v[:,None]>>torch.arange(4))&1).float() for v in (k,a)],-1)
    g=m.gate_logits(x).sigmoid(); trust=k==a; logits=m.table_logits(); ok=logits.argmax(-1)==TARGET
    return {'gate_correct':int(((g>=.5)==trust).sum()),'gate_total':256,'max_false_write':g[~trust].max().item(),'min_true_write':g[trust].min().item(),'transition_correct':int(ok.sum()),'transition_total':ok.numel(),'intersection_correct':int(ok[1].sum()),'conflict_correct':int((ok[1]&((M[1]&S[1])==0)).sum()),'conflict_total':int(((M[1]&S[1])==0).sum()),'min_candidate_margin':(-logits.topk(2,dim=-1).values.diff(dim=-1)).min().item()}

@torch.no_grad()
def evaluate(m,domain,n,paired,mode):
    x,op,mask,r,t=batch(970000+n+int(paired),n,128,domain,paired); q=roll(ORACLE,r*t,op,mask)[:,-1]
    g=m.gate_logits(x).sigmoid(); logits=m.table_logits(); table=logits.softmax(-1)
    if mode in ('hard','oracle_candidate'): g=(g>=.5).float()
    if mode in ('hard','oracle_gate'): table=F.one_hot(logits.argmax(-1),15).float()
    if mode=='oracle_gate': g=t.float()
    if mode=='oracle_candidate': table=ORACLE
    p=roll(table,r*g,op,mask)[:,-1]; pm,qm=p@PROJ,q@PROJ
    out={'state_tv':(.5*(p-q).abs().sum(-1)).mean().item(),'marginal_score':(1-.5*(pm-qm).square().sum(-1)).mean().item()}
    if paired:
        a,b=pm.chunk(2); qa,qb=qm.chunk(2); dq=qb-qa
        out['normalized_shift']=(1-((b-a)-dq).abs().sum(-1)/dq.abs().sum(-1)).mean().item()
    return out

def selftest():
    assert ORACLE.shape==(3,15,15,15) and torch.equal(ORACLE.sum(-1),torch.ones(3,15,15))
    p=torch.zeros(15); p[0]=p[1]=.5; q=torch.zeros(15); q[2]=1
    assert torch.equal(p@PROJ,q@PROJ)
    ap=p@ORACLE[1,0]; aq=q@ORACLE[1,0]; assert not torch.equal(ap@PROJ,aq@PROJ)
    for domain in ('train','near','mixed'):
        x,op,mask,r,t=batch(123,48,16,domain,True)
        assert torch.equal((x[...,:4]==x[...,4:]).all(-1),t)
        assert torch.equal(x[:16,2:],x[16:,2:]) and torch.equal(op[:16],op[16:]) and torch.equal(mask[:16],mask[16:]) and torch.equal(r[:16],r[16:])
        h=roll(ORACLE,r*t,op,mask); assert torch.allclose(h.sum(-1),torch.ones_like(r),atol=1e-6)
        assert torch.equal(h[:,1],h[:,-1]); assert (h[:16,-1]!=h[16:,-1]).any(-1).all()
    return {'alias_before':(p@PROJ).tolist(),'alias_after_a':(ap@PROJ).tolist(),'alias_after_b':(aq@PROJ).tolist(),'transition_count':TARGET.numel()}

def main(steps=240):
    torch.set_num_threads(1); result={'selftest':selftest(),'steps':steps,'train_batch':32,'train_length':12,'torch':torch.__version__,'arms':{}}
    for arm in ARMS:
        rows=[]
        for seed in SEEDS:
            m=train(arm,seed,steps); row={'seed':seed,'parameters':sum(v.numel() for v in m.parameters()),'certificate':certificate(m),'eval':{}}
            for domain,n,paired,mode in itertools.product(('near','mixed'),(12,48,128),(False,True),('soft','hard','oracle_gate','oracle_candidate')):
                row['eval'][f'{domain}/{n}/{"paired" if paired else "stream"}/{mode}']=evaluate(m,domain,n,paired,mode)
            rows.append(row)
        result['arms'][arm]=rows; print(arm,'finished',flush=True,file=sys.stderr)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('--steps',type=int,default=240); args=ap.parse_args(); print(json.dumps(main(args.steps),indent=2,sort_keys=True))
