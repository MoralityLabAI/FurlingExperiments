"""Exact special-case factorization for independent singleton removals."""
from fractions import Fraction as F
from sparse_memory import Event,Q

class AnchoredProduct:
    """Start with all roles; anchor is last bit, never removed.

    Only independent probabilistic singleton removals or certain reset are
    supported. Reject every other event before changing state.
    """
    def __init__(self,width):
        if type(width) is not int or width<1: raise ValueError('width')
        self.width=width; self.full=(1<<width)-1; self.p=[F(1) for _ in range(width)]

    def step(self,event):
        event.validate(self.full)
        if event.rate==0: return
        if event.op=='reset' and event.rate==Q:
            self.p=[F(1) for _ in self.p]; return
        removed=self.full^event.mask
        if event.op!='intersect' or removed.bit_count()!=1 or removed&(1<<(self.width-1)):
            raise ValueError('event outside certified product family')
        i=removed.bit_length()-1
        self.p[i]*=1-F(event.rate,Q)

    def support_count(self): return 1<<sum(0<p<1 for p in self.p)

    def role_report(self):
        # E[X_i/|S|] = p_i * E[1/(1+sum_{j!=i} X_j)].
        # Exact Poisson-binomial convolution for each role.
        out=[]
        for i,pi in enumerate(self.p):
            if not pi: out.append(F(0)); continue
            poly=[F(1)]
            for j,pj in enumerate(self.p):
                if j==i: continue
                new=[F(0)]*(len(poly)+1)
                for k,c in enumerate(poly):
                    new[k]+=c*(1-pj); new[k+1]+=c*pj
                poly=new
            out.append(pi*sum(c/F(k+1) for k,c in enumerate(poly)))
        assert sum(out)==1
        return out

if __name__=='__main__':
    import json,time
    rows=[]
    for n in (12,16,24,32):
        a=AnchoredProduct(n); t=time.perf_counter()
        for i in range(n-1):a.step(Event('intersect',a.full^(1<<i),Q//2))
        update=time.perf_counter()-t;t=time.perf_counter(); report=a.role_report(); elapsed=time.perf_counter()-t
        rows.append(dict(width=n,support_count=a.support_count(),stored_probabilities=len(a.p),update_seconds=update,query_seconds=elapsed,anchor_probability=str(report[-1]),other_probability=str(report[0])))
    print(json.dumps(rows,indent=2))
