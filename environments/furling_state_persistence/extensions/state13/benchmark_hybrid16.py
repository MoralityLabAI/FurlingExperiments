import json,time
from fractions import Fraction as F
from collections import Counter
from routing import make
from followup15 import stress
from hybrid16 import step
from weighted_dd import Diagram,ResourceLimit
from hybrid import push,tv

def run(n,es):
    a=make(n);p={a.full:F(1)};ref=True;audits=missing=0;err=F(0);times=0;stop=None;routes=Counter();peak_dd=0;peak_cells=0;max_bound=F(0)
    for e in es:
        t=time.perf_counter()
        try:a,route=step(a,e)
        except ResourceLimit as ex:times+=time.perf_counter()-t;stop=str(ex);break
        times+=time.perf_counter()-t;routes[route]+=1;max_bound=max(max_bound,a.bound)
        if isinstance(a,Diagram):peak_dd=max(peak_dd,a.nodes())
        else:peak_cells=max(peak_cells,a.cells())
        if ref:
            q=push(p,e,a.full)
            if len(q)>8192:ref=False
            else:p=q
        if ref:
            try:q=a.explicit(8192)
            except ResourceLimit:missing+=1;continue
            d=tv(p,q);assert d<=a.bound<=a.budget;audits+=1;err=max(err,d)
        else:missing+=1
    return dict(completed=a.turn,total=len(es),stop=stop,seconds=times,routes=dict(routes),peak_dd_nodes=peak_dd,peak_mixture_cells=peak_cells,audits=audits,missing_audits=missing,max_tv=float(err),bound=float(a.bound),max_bound=float(max_bound))

def main():
    rows=[]
    for n in (24,48,64):
        for root in range(3):
            seed=170000+root;r=run(n,list(stress(n,seed,128)));rows.append({'width':n,'seed':seed,**r});print(n,root,r,flush=True)
    with open('hybrid16_receipt.json','w') as f:json.dump(rows,f,indent=2)
if __name__=='__main__':main()
