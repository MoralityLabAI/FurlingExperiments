"""STATE-11: posterior acceptance and top-k support compression gym."""
import json
from pathlib import Path
import torch
from compositional import Candidate,grid,bits,target_bits,SEEDS
from uncertainty import Raw,Structured,sample
ROOT=Path(__file__).resolve().parent

@torch.no_grad()
def table(n,model=None):
    s,m,op=grid(n); v=2**n-1; chunks=[]
    for j in range(0,len(s),4096):
        a,b,c=s[j:j+4096],m[j:j+4096],op[j:j+4096]
        p=target_bits(a,b,c,n) if model is None else (model(a,b,c,n)>=0).int()
        pred=(p.long()*(1<<torch.arange(n))).sum(-1)
        assert (pred>0).all(); chunks.append(pred-1)
    return torch.cat(chunks).reshape(v,v,3).permute(2,1,0).contiguous()

@torch.no_grad()
def run_stream(n,length,seed,oracle_map,learned_map,raw,structured,batch_size=64):
    assert torch.equal(oracle_map,learned_map)
    v=2**n-1; rng=torch.Generator().manual_seed(620000+n*100+length)
    op=torch.randint(3,(batch_size,length),generator=rng); mask=torch.randint(v,(batch_size,length),generator=rng)
    valid=torch.rand(batch_size,length,generator=rng)<.6
    k,nobs,y,q=[z.reshape(batch_size,length) for z in sample(720000+n*100+length,batch_size*length,9,128)]
    rates={'oracle':q,'raw':raw(k,nobs),'structured':structured(k,nobs),'mle':k/nobs,'constant':torch.full_like(q,.4)}
    variants={**rates,**{f'top{k}':q for k in (1,4,8,16,32)}}
    states={name:torch.zeros(batch_size,v,dtype=torch.float64) for name in variants}
    for p in states.values():p[:,-1]=1
    bounds={name:torch.zeros(batch_size,dtype=torch.float64) for name in variants}; max_violation={name:0. for name in variants}
    peak=0; occupancy=0.
    for i in range(length):
        for name,rate in variants.items():
            p=states[name]; idx=(oracle_map if name=='oracle' or name.startswith('top') else learned_map)[op[:,i],mask[:,i]]
            cand=torch.zeros_like(p).scatter_add_(1,idx,p); g=(rate[:,i]*valid[:,i]).double(); nxt=(1-g[:,None])*p+g[:,None]*cand
            if name.startswith('top'):
                values,ix=nxt.topk(min(int(name[3:]),v),dim=1); discarded=1-values.sum(-1); nxt=torch.zeros_like(nxt).scatter_(1,ix,values/values.sum(-1,keepdim=True)); bounds[name]+=discarded.clamp_min(0)
            else: bounds[name]+=(g-(q[:,i]*valid[:,i]).double()).abs()
            states[name]=nxt
        exact=states['oracle']; peak=max(peak,int((exact>1e-12).sum(-1).max())); occupancy+=float((exact>1e-12).sum(-1).float().mean())
        for name,p in states.items():
            tv=.5*(p-exact).abs().sum(-1); max_violation[name]=max(max_violation[name],float((tv-bounds[name]).max())); assert (tv<=bounds[name]+1e-9).all()
    proj=bits(torch.arange(1,v+1),n).double(); proj/=proj.sum(-1,keepdim=True); result={}
    for name,p in states.items():
        tv=.5*(p-exact).abs().sum(-1); err=.5*((p-exact)@proj).square().sum(-1)
        result[name]={'final_state_tv':float(tv.mean()),'final_role_score':float(1-err.mean()),'mean_capped_bound':float(bounds[name].clamp_max(1).mean()),'max_bound_violation':max_violation[name]}
    return {'seed':seed,'width':n,'length':length,'batch':batch_size,'mean_exact_occupancy':occupancy/length,'peak_exact_occupancy':peak,'results':result}

def main():
    torch.set_num_threads(1); rows=[]
    for seed in SEEDS:
        c=Candidate('exists'); c.load_state_dict(torch.load(ROOT/f'candidate_exists_{seed}.pt',weights_only=True)); raw=Raw(); raw.load_state_dict(torch.load(ROOT/f'uncertainty_raw_{seed}.pt',weights_only=True)); structured=Structured(); structured.load_state_dict(torch.load(ROOT/f'uncertainty_structured_{seed}.pt',weights_only=True))
        for n in (4,6,8):
            ref,learned=table(n),table(n,c)
            for length in (12,48,128): rows.append(run_stream(n,length,seed,ref,learned,raw,structured))
    return {'conditions':len(rows),'shared_test_streams_across_model_seeds':True,'rows':rows}
if __name__=='__main__':print(json.dumps(main(),indent=2))
