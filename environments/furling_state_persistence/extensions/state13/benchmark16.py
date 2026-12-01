"""STATE-16 benchmark: frozen STATE-15 stress and known-order correlation diagnostic."""
import json, platform, time
from fractions import Fraction as F
from weighted_dd import Diagram, ResourceLimit, Event
from hybrid import push,tv
from followup15 import stress

def run(n,es,order=None,cap=1024,alloc=16000,work=50000,approx=True,audit=True):
    a=Diagram(n,F(1,100),node_cap=cap,alloc_cap=alloc,work_cap=work,order=order,approx=approx)
    peak=a.nodes(); peakalloc=peak; peakwork=0; rounded=0; stop=None; times=0.;checks=0;missing=0;error=F(0)
    p={a.full:F(1)};ref=True
    for e in es:
        start=time.perf_counter()
        try:r=a.step(e)
        except ResourceLimit as ex:times+=time.perf_counter()-start;stop=str(ex);break
        times+=time.perf_counter()-start;peak=max(peak,a.nodes());peakalloc=max(peakalloc,r['allocated']);peakwork=max(peakwork,r['work']);rounded+=r['quantized_bits'] is not None
        if audit:
            if ref:
                q=push(p,e,a.full)
                if len(q)>8192:ref=False
                else:p=q
            if ref and a.supports()<=8192:
                d=tv(p,a.explicit(8192));assert d<=a.bound<=a.budget;checks+=1;error=max(error,d)
            else:missing+=1
    return a,dict(completed=a.turn,total=len(es),stop=stop,nodes=a.nodes(),peak_nodes=peak,peak_update_allocations=peakalloc,peak_update_work=peakwork,seconds=times,rounded_steps=rounded,bound=float(a.bound),audits=checks,missing_audits=missing,max_tv=float(error),supports=a.supports())

def paired(n):
    k=n//2-1; full=(1<<n)-1
    es=[Event('intersect',full^((1<<i)|(1<<(i+n//2))),F(1,2)) for i in range(k)]
    order=tuple(j for i in range(n//2) for j in (i,i+n//2))
    return es,order

def main():
    result={'python':platform.python_version(),'config':{'retained_nodes':1024,'transaction_allocations':16000,'transaction_work':50000,'error_budget':.01},'structured':[],'stress':[]}
    for n in (12,24,32,64):
        es,order=paired(n);row={'width':n,'events':len(es)}
        for label,o in [('natural',None),('grouped',order)]:
            a,r=run(n,es,o,approx=False,audit=n<=24);row[label]=r
            if a.turn==len(es):
                assert a.supports()==1<<len(es) and a.bound==0
                t=time.perf_counter();q=a.report();r['query_seconds']=time.perf_counter()-t;assert sum(q)==1
            print('structured',n,label,r['completed'],r['nodes'],flush=True)
        result['structured'].append(row)
    for n in (24,48,64):
        for root in range(3):
            seed=170000+root;es=list(stress(n,seed,128));row={'width':n,'seed':seed}
            a,row['dd']=run(n,es);result['stress'].append(row)
            print('stress',n,root,row['dd'],flush=True)
            with open('receipt16.json','w') as f:json.dump(result,f,indent=2)
    return result
if __name__=='__main__':
    result=main()
    with open('receipt16.json','w') as f:json.dump(result,f,indent=2)
