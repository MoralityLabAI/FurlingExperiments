"""STATE-14: exact rational mixtures of disjoint support blocks."""
from collections import defaultdict
from fractions import Fraction as F
from hybrid import Block, Blocks, Event, ResourceLimit, OPS, target, tv, push, role_report


def key(b):
    return tuple((f.mask, tuple(sorted(f.p.items()))) for f in b.factors)


def canonical(b):
    return b.split_constants()


def condition(block, mask, hit):
    p={s:w for s,w in block.p.items() if bool(s&mask)==hit}
    z=sum(p.values(),F(0))
    return z, Block(block.mask,{s:w/z for s,w in p.items()}) if z else None


def project(b,mask):
    factors=[]
    for f in b.factors:
        p=defaultdict(F)
        for s,w in f.p.items(): p[s&mask]+=w
        factors.append(Block(f.mask,dict(p)))
    return canonical(Blocks(b.width,tuple(factors)))


def accepted_intersection(b,mask):
    """Partition by first hit. No-hit branch retains the old support."""
    prefix=[]; weight=F(1)
    for i,f in enumerate(b.factors):
        z,hit=condition(f,mask,True)
        if z:
            yield weight*z,project(Blocks(b.width,tuple(prefix+[hit]+list(b.factors[i+1:]))),mask)
        z,miss=condition(f,mask,False)
        if not z: return
        prefix.append(miss); weight*=z
    if weight: yield weight,canonical(Blocks(b.width,tuple(prefix)))


def valid(b):
    mask=0; nonempty=False
    for f in b.factors:
        assert f.mask and not mask&f.mask and sum(f.p.values())==1
        assert all(not s&~f.mask and w>0 for s,w in f.p.items())
        mask|=f.mask; nonempty|=0 not in f.p
    assert mask==b.full and nonempty


class Mixture:
    def __init__(self,width,budget=F(1,100),components=64,cells=8192,merge_cap=256,route='hybrid'):
        if type(width) is not int or width<1 or not isinstance(budget,F) or not 0<=budget<=1 or any(type(x) is not int or x<1 for x in (components,cells,merge_cap)) or cells<width or route not in ('hybrid','branch','adaptive'):
            raise ValueError('configuration')
        self.width=width; self.full=(1<<width)-1; self.budget=budget
        self.cap=components; self.cell_cap=cells; self.merge_cap=merge_cap; self.route=route
        self.parts=[(F(1),Blocks.point(width,self.full))]; self.bound=F(0); self.turn=0; self.routes={}
        self.peak_candidates=1

    def cells(self): return sum(b.cells() for _,b in self.parts)
    def support_upper(self): return min(self.full,sum(b.support_count() for _,b in self.parts))

    def report(self):
        out=[F(0)]*self.width
        for w,b in self.parts:
            for i,p in enumerate(b.report()): out[i]+=w*p
        assert sum(out)==1
        return out

    def explicit(self,cap=65536):
        if sum(b.support_count() for _,b in self.parts)>cap: raise ResourceLimit('enumeration cap (component atom upper bound)')
        p=defaultdict(F)
        for w,b in self.parts:
            for s,v in b.exact(cap).items(): p[s]+=w*v
        return dict(p)

    def step(self,e):
        e.validate(self.full); r=e.rate; routes=defaultdict(int); merged={}
        def add(w,b):
            if not w: return
            b=canonical(b); valid(b); k=key(b)
            if k in merged: merged[k]=(merged[k][0]+w,b)
            else: merged[k]=(w,b)
        c=1-r if e.op in ('replace','reset') else F(1)
        if not r:
            for w,b in self.parts: add(w,b)
            routes['noop']+=1
        elif e.op in ('replace','reset'):
            for w,b in self.parts: add(w*(1-r),b)
            add(r,Blocks.point(self.width,target(self.full,e,self.full)))
            routes['replacement']+=1
        else:
            for w,b in self.parts:
                if self.route!='branch' and b.guaranteed()&e.mask:
                    try:
                        nxt=b.apply_intersect(e,self.merge_cap)
                        if nxt.cells()>self.cell_cap: raise ResourceLimit('local cells')
                        add(w,nxt); routes['local']+=1; continue
                    except ResourceLimit: pass
                add(w*(1-r),b)
                for z,nxt in accepted_intersection(b,e.mask): add(w*r*z,nxt)
                routes['first_hit']+=1
        candidates=list(merged.values()); assert sum(w for w,_ in candidates)==1
        # Exact recoding when a fragmented mixture has a small atom upper bound.
        # Keep large products implicit. Only enumerate a bounded number of atoms.
        if self.route=='adaptive' and len(candidates)>1 and sum(b.support_count() for _,b in candidates)<=1024:
            joint=defaultdict(F)
            for w,b in candidates:
                for s,v in b.exact(1024).items(): joint[s]+=w*v
            packed=canonical(Blocks(self.width,(Block(self.full,dict(joint)),)))
            valid(packed)
            if packed.cells()<=self.cell_cap and 2*packed.cells()<=sum(b.cells() for _,b in candidates):
                candidates=[(F(1),packed)]; routes['exact_recode']+=1
        # Two feasible greedy orders; choose the one retaining most mass.
        # This is a heuristic, not a proof of optimal packing.
        def choose(order):
            kept=[]; cells=0; mass=F(0)
            for w,b in sorted(candidates,key=order):
                k=b.cells()
                if len(kept)<self.cap and cells+k<=self.cell_cap:
                    kept.append((w,b)); cells+=k; mass+=w
            return mass,kept
        if len(candidates)<=self.cap and sum(b.cells() for _,b in candidates)<=self.cell_cap:
            mass,kept=F(1),candidates
        else:
            mass,kept=max((choose(lambda x:(-x[0],key(x[1]))),choose(lambda x:(-x[0]/x[1].cells(),key(x[1])))),key=lambda x:x[0])
        tail=1-mass; bound=min(F(1),c*self.bound+tail)
        if not mass or bound>self.budget: raise ResourceLimit(f'mixture budget: tail={float(tail):.6g}, bound={float(bound):.6g}')
        # All proposals were local; commit only after certificate passes.
        self.parts=[(w/mass,b) for w,b in kept]; self.bound=bound; self.turn+=1
        self.peak_candidates=max(self.peak_candidates,len(candidates))
        for k,v in routes.items(): self.routes[k]=self.routes.get(k,0)+v
        return {'components':len(self.parts),'cells':self.cells(),'tail':tail,'bound':bound,'proposed':len(candidates)}
