"""Integer Mobius inversion and width-independent local signature certificate."""
import json,random
from fractions import Fraction
import torch
from compositional import Candidate,grid,bits,target_bits,SEEDS

def zeta(a,n):
    a=list(a)
    for i in range(n):
        for s in range(1<<n):
            if s&(1<<i): a[s]+=a[s^(1<<i)]
    return a

def mobius(a,n):
    a=list(a)
    for i in range(n):
        for s in range(1<<n):
            if s&(1<<i): a[s]-=a[s^(1<<i)]
    return a

def observability(n):
    rng=random.Random(20261201+n); full=(1<<n)-1
    weights=[0]+[rng.randrange(1,100) for _ in range(full)]; total=sum(weights)
    # Directly evaluate the observed total mass on M after the intersection.
    # For disjoint S it is zero; otherwise it is one, regardless of |S&M|.
    if n<=8:
        observed=[sum(weights[s] for s in range(1,full+1) if s&m) for m in range(full+1)]
        recovered=mobius([total-observed[full^a] for a in range(full+1)],n)
        assert recovered==weights
        # Check actual uniform-coordinate reports at every M for width 4.
        if n==4:
            for m in range(1,full+1):
                y=[sum(Fraction(weights[s],((s&m) or s).bit_count()) for s in range(1,full+1) if ((s&m) or s)&(1<<i)) for i in range(n)]
                assert sum(y[i] for i in range(n) if m&(1<<i))==observed[m]
    cumulative=zeta(weights,n); assert mobius(cumulative,n)==weights
    return {'width':n,'supports':full,'affine_dimension':full-1,'roundtrip_exact':True,'direct_query_checked':n<=8}

@torch.no_grad()
def local_signatures(directory):
    # Every feasible signature in arbitrary width has a witness in width <=4:
    # local bits plus existence of S, M, and overlap require at most 3 other slots.
    # Enumerate n=1..4 independently and compare all reachable signatures.
    signatures={}
    for n in range(1,5):
        s,m,op=grid(n); a,b=bits(s,n),bits(m,n); z=a*b; g=(z.sum(-1)>0).int(); q=target_bits(s,m,op,n)
        for j in range(len(s)):
            for i in range(n):
                key=(int(a[j,i]),int(b[j,i]),int(op[j]),int(g[j])); v=int(q[j,i]); assert signatures.get(key,v)==v; signatures[key]=v
    # g=0 forbids (1,1); g=1 permits all four local bit pairs. S and M nonempty
    # are satisfiable for all remaining patterns with at most 3 coordinates.
    expected={(a,b,op,g) for a in (0,1) for b in (0,1) for op in range(3) for g in (0,1) if not(a==b==1 and g==0)}
    assert set(signatures)==expected
    keys=sorted(signatures); inp=torch.tensor([[a,b,a*b,*[float(op==o) for o in range(3)],g] for a,b,op,g in keys],dtype=torch.float32); target=torch.tensor([signatures[k] for k in keys])
    rows=[]
    for seed in SEEDS:
        model=Candidate('exists'); model.load_state_dict(torch.load(f'{directory}/candidate_exists_{seed}.pt',weights_only=True)); logits=model.net(inp).squeeze(-1); ok=(logits>=0)==target.bool()
        rows.append({'seed':seed,'correct':int(ok.sum()),'total':len(keys),'min_signed_logit':float(((2*target-1)*logits).min())}); assert ok.all()
    return {'signature_count':len(keys),'models':rows,'scope':'hard threshold, exact structural overlap predicate, all finite widths within reliable feature evaluation'}

if __name__=='__main__':
    import pathlib
    torch.set_num_threads(1); print(json.dumps({'observability':[observability(n) for n in (1,4,6,8,12)],'signature_certificate':local_signatures(pathlib.Path(__file__).resolve().parent)},indent=2))
