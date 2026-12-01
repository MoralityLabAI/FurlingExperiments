"""STATE-16: exact rational weighted ordered decision diagrams, stdlib only."""
from __future__ import annotations
from collections import defaultdict
from fractions import Fraction as F
from functools import lru_cache
from hybrid import Event, ResourceLimit

ZERO, ONE = F(0), F(1)

class Manager:
    """Nodes are (level, P(bit=1), low, high); 0 impossible, 1 terminal.
    Every positive path has exactly n bits. Interned conditional suffix laws.
    Each transaction has its own manager; failed proposals cannot mutate history.
    """
    def __init__(self, order, alloc_cap=30000, work_cap=100000):
        self.order=tuple(order); self.n=len(order); self.alloc_cap=alloc_cap; self.work_cap=work_cap
        if set(order)!=set(range(self.n)) or not self.n: raise ValueError('order')
        self.nodes=[None,None]; self.intern={}; self.work=0
    def tick(self):
        self.work+=1
        if self.work>self.work_cap: raise ResourceLimit('DD work cap')
    def mk(self,l,p,a,b):
        self.tick()
        assert 0<=p<=1
        if p==0: b=0
        if p==1: a=0
        assert (p==1)==(a==0) and (p==0)==(b==0)
        if l==self.n-1: assert a in (0,1) and b in (0,1)
        else: assert all(not x or self.nodes[x][0]==l+1 for x in (a,b))
        k=(l,p,a,b)
        if k not in self.intern:
            if len(self.nodes)-2>=self.alloc_cap: raise ResourceLimit('DD allocation cap')
            self.intern[k]=len(self.nodes); self.nodes.append(k)
        return self.intern[k]
    def point(self,s):
        v=1
        for l in reversed(range(self.n)):
            bit=bool(s&(1<<self.order[l])); v=self.mk(l,F(bit),0 if bit else v,v if bit else 0)
        return v
    def copy_from(self,other,root):
        assert self.order==other.order
        @lru_cache(None)
        def cp(v):
            if v<2:return v
            l,p,a,b=other.nodes[v]; return self.mk(l,p,cp(a),cp(b))
        return cp(root)
    def count(self,root):
        @lru_cache(None)
        def f(v):
            if v<2:return v
            _,_,a,b=self.nodes[v]; return f(a)+f(b)
        return f(root)
    def reachable(self,root):
        seen=set(); stack=[root]
        while stack:
            v=stack.pop()
            if v<2 or v in seen:continue
            seen.add(v); stack.extend(self.nodes[v][2:])
        return seen
    def explicit(self,root,cap=8192):
        if self.count(root)>cap:raise ResourceLimit('DD enumeration cap')
        p={}
        def f(v,s,w):
            if v==1:p[s]=w;return
            l,r,a,b=self.nodes[v]
            if a:f(a,s,w*(1-r))
            if b:f(b,s|(1<<self.order[l]),w*r)
        f(root,0,ONE); return p
    def operators(self):
        """Return transaction-local memoized convex mixture and intersection."""
        @lru_cache(None)
        def mix(a,b,w): # w is weight of b
            self.tick()
            if not w or a==b:return a
            if w==1:return b
            if a>b:return mix(b,a,1-w)
            assert a>=2 and b>=2
            l,p,a0,a1=self.nodes[a]; j,q,b0,b1=self.nodes[b]; assert l==j
            lo=combine(((1-w)*(1-p),a0),(w*(1-q),b0)); hi=combine(((1-w)*p,a1),(w*q,b1))
            return join(l,lo,hi)[1]
        def combine(x,y):
            u,a=x; v,b=y
            if not u:return y
            if not v:return x
            return u+v,mix(a,b,v/(u+v))
        def join(l,x,y):
            u,a=x; v,b=y
            if not u+v:return ZERO,0
            return u+v,self.mk(l,v/(u+v),a if u else 0,b if v else 0)
        def scale(x,w):return (x[0]*w,x[1]) if w and x[0] else (ZERO,0)
        def intersect(root,mask):
            @lru_cache(None)
            def project(v):
                self.tick()
                if v<2:return v
                l,p,a,b=self.nodes[v]
                x,y=project(a),project(b)
                if mask&(1<<self.order[l]):return self.mk(l,p,x,y)
                return self.mk(l,ZERO,combine((1-p,x),(p,y))[1],0)
            @lru_cache(None)
            def split(v): # (miss mass, unchanged miss root), (hit mass, projected hit root)
                self.tick()
                if v==0:return (ZERO,0),(ZERO,0)
                if v==1:return (ONE,1),(ZERO,0)
                l,p,a,b=self.nodes[v]; m0,h0=split(a); m0=scale(m0,1-p); h0=scale(h0,1-p)
                if mask&(1<<self.order[l]):
                    return join(l,m0,(ZERO,0)),join(l,h0,(p,project(b)) if p else (ZERO,0))
                m1,h1=split(b); m1=scale(m1,p); h1=scale(h1,p)
                return join(l,m0,m1),join(l,combine(h0,h1),(ZERO,0))
            miss,hit=split(root); total,out=combine(miss,hit); assert total==1
            return out
        return mix,intersect
    def round_edges(self,root,bits,alloc_cap,work_cap):
        """Rebuild with rounded Bernoulli edges. Exact coupling bound, visits under old law."""
        dst=Manager(self.order,alloc_cap,work_cap); den=1<<bits
        def rounded(p):return F((2*p.numerator*den+p.denominator)//(2*p.denominator),den)
        levels=defaultdict(list)
        for v in self.reachable(root):levels[self.nodes[v][0]].append(v)
        reach={root:ONE}; bound=ZERO
        for l in range(self.n):
            for v in levels[l]:
                _,p,a,b=self.nodes[v]; w=reach.get(v,ZERO); r=rounded(p); bound+=w*abs(r-p)
                if a:reach[a]=reach.get(a,ZERO)+w*(1-p)
                if b:reach[b]=reach.get(b,ZERO)+w*p
        @lru_cache(None)
        def rebuild(v):
            if v<2:return v
            l,p,a,b=self.nodes[v]; r=rounded(p)
            return dst.mk(l,r,rebuild(a) if r<1 else 0,rebuild(b) if r else 0)
        r=rebuild(root);return dst,r,min(ONE,bound)
    def swap(self,root,j,alloc_cap,work_cap):
        """Exact adjacent variable swap. Reconstruct local joint law; suffixes shared."""
        if not 0<=j<self.n-1:raise ValueError('swap')
        order=list(self.order);order[j],order[j+1]=order[j+1],order[j]
        dst=Manager(order,alloc_cap,work_cap)
        @lru_cache(None)
        def cp(v):
            if v<2:return v
            l,p,a,b=self.nodes[v]
            if l!=j:return dst.mk(l,p,cp(a),cp(b))
            # For each y value, construct conditional x node.
            branches=[]
            for y in (0,1):
                weights=[]; children=[]
                for w,z in ((1-p,a),(p,b)):
                    if not w:weights.append(ZERO);children.append(0);continue
                    k,q,c,d=self.nodes[z];assert k==j+1
                    wt=w*(q if y else 1-q);weights.append(wt);children.append(cp(d if y else c) if wt else 0)
                total=sum(weights);branches.append((total,dst.mk(j+1,weights[1]/total,*children) if total else 0))
            return dst.mk(j,branches[1][0],branches[0][1],branches[1][1])
        return dst,cp(root)
    def report(self,root):
        """Exact cardinality-polynomial forward/backward pass, no support enumeration."""
        @lru_cache(None)
        def suffix(v):
            if v==0:return ()
            if v==1:return (ONE,)
            l,p,a,b=self.nodes[v];x=suffix(a);y=suffix(b);r=[ZERO]*(self.n-l+1)
            for i,w in enumerate(x):r[i]+=(1-p)*w
            for i,w in enumerate(y):r[i+1]+=p*w
            while len(r)>1 and not r[-1]:r.pop()
            return tuple(r)
        report=[ZERO]*self.n;front={root:{0:ONE}}
        for l,bit in enumerate(self.order):
            nxt=defaultdict(lambda:defaultdict(F))
            for v,counts in front.items():
                _,p,a,b=self.nodes[v]
                for k,w in counts.items():
                    if a:nxt[a][k]+=w*(1-p)
                    if b:
                        w1=w*p;nxt[b][k+1]+=w1
                        report[bit]+=w1*sum((z/F(k+1+i) for i,z in enumerate(suffix(b)) if z),ZERO)
            front=nxt
        assert sum(report)==1
        return report

class Diagram:
    def __init__(self,width,budget=F(1,100),node_cap=2048,alloc_cap=30000,work_cap=100000,order=None,approx=True):
        if type(width) is not int or not 1<=width<=128 or not isinstance(budget,F) or not 0<=budget<=1 or not width<=node_cap<=alloc_cap or work_cap<width:raise ValueError('configuration')
        self.width=width;self.full=(1<<width)-1;self.budget=budget;self.node_cap=node_cap;self.alloc_cap=alloc_cap;self.work_cap=work_cap;self.approx=approx
        self.m=Manager(range(width) if order is None else order,alloc_cap,work_cap);self.root=self.m.point(self.full);self.bound=ZERO;self.turn=0
    def nodes(self):return len(self.m.reachable(self.root))
    def supports(self):return self.m.count(self.root)
    def explicit(self,cap=8192):return self.m.explicit(self.root,cap)
    def report(self):return self.m.report(self.root)
    def step(self,e):
        e.validate(self.full);c=1-e.rate if e.op in ('replace','reset') else ONE;bound=c*self.bound
        if not e.rate:
            self.turn+=1;return {'nodes':self.nodes(),'allocated':0,'work':0,'tail_bound':ZERO,'quantized_bits':None}
        m=Manager(self.m.order,self.alloc_cap,self.work_cap)
        if c==0:r=m.point(e.mask if e.op=='replace' else self.full)
        else:
            old=m.copy_from(self.m,self.root);mix,intersect=m.operators()
            accepted=intersect(old,e.mask) if e.op=='intersect' else m.point(e.mask if e.op=='replace' else self.full)
            r=mix(old,accepted,e.rate)
        exact_nodes=len(m.reachable(r));alloc=len(m.nodes)-2;work=m.work;quant=None;tail=ZERO
        if exact_nodes>self.node_cap:
            if not self.approx:raise ResourceLimit('DD retained node cap')
            # Largest allowed grid precision first. Each candidate has its own
            # capped workspace; total attempts are bounded by this fixed list.
            for bits in (16,12,10,8,6,4,2,1):
                try:d,v,t=m.round_edges(r,bits,self.alloc_cap,self.work_cap)
                except ResourceLimit:continue
                if len(d.reachable(v))<=self.node_cap and bound+t<=self.budget:
                    m,r,quant,tail=d,v,bits,t;break
            else:raise ResourceLimit('DD rounding cannot meet node/error budget')
        dst=Manager(m.order,self.alloc_cap,self.work_cap);root=dst.copy_from(m,r)
        assert bound+tail<=self.budget and len(dst.nodes)-2<=self.node_cap
        self.m,self.root,self.bound,self.turn=dst,root,bound+tail,self.turn+1
        return {'nodes':self.nodes(),'allocated':alloc,'work':work,'tail_bound':tail,'quantized_bits':quant,'exact_nodes':exact_nodes}
    def improve_order(self,positions):
        """One-pass exact adjacent swap hill-climbing, commit only smaller diagrams."""
        accepted=0;attempts=0
        for j in positions:
            attempts+=1
            try:m,r=self.m.swap(self.root,j,self.alloc_cap,self.work_cap)
            except ResourceLimit:continue
            if len(m.reachable(r))<self.nodes():
                dst=Manager(m.order,self.alloc_cap,self.work_cap);root=dst.copy_from(m,r);self.m,self.root=dst,root;accepted+=1
        return accepted,attempts
