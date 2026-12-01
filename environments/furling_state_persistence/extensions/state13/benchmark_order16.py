import json,time
from fractions import Fraction as F
from weighted_dd import Diagram,ResourceLimit
from ordering16 import cluster_step
from benchmark16 import paired
from followup15 import stress
from hybrid import push,tv

def run(n,es,cap=1024,audit=True):
    a=Diagram(n,F(1,100),node_cap=cap,alloc_cap=16000,work_cap=50000);p={a.full:F(1)};ref=True;audits=missing=swaps=rounds=clusters=0;peak=a.nodes();err=F(0);times=0;stop=None
    for e in es:
        t=time.perf_counter()
        try:a,r,s,route=cluster_step(a,e)
        except ResourceLimit as ex:stop=str(ex);times+=time.perf_counter()-t;break
        times+=time.perf_counter()-t;swaps+=s;clusters+=route=='cluster';rounds+=r['quantized_bits'] is not None;peak=max(peak,a.nodes())
        if audit:
            if ref:
                q=push(p,e,a.full)
                if len(q)>8192:ref=False
                else:p=q
            if ref and a.supports()<=8192:
                d=tv(p,a.explicit());assert d<=a.bound<=a.budget;err=max(err,d);audits+=1
            else:missing+=1
    return dict(completed=a.turn,total=len(es),stop=stop,seconds=times,swaps=swaps,clusters=clusters,rounded_steps=rounds,peak_nodes=peak,nodes=a.nodes(),supports=a.supports(),audits=audits,missing_audits=missing,max_tv=float(err),bound=float(a.bound))

def main():
    out={'structured':[],'stress':[]}
    for n in (12,24,32,64):
        es,_=paired(n);r=run(n,es,audit=n<=24);out['structured'].append({'width':n,**r});print(n,r,flush=True)
    for n in (24,48,64):
        for root in range(3):
            seed=170000+root;r=run(n,list(stress(n,seed,128)));out['stress'].append({'width':n,'seed':seed,**r});print(n,root,r,flush=True)
    with open('ordering_receipt.json','w') as f:json.dump(out,f,indent=2)
if __name__=='__main__':main()
