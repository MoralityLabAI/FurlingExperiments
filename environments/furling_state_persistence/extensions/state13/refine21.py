"""STATE-21: residual action-value correction on a frozen scorer."""
import math
from meta20 import encode,refine,affine,rank
from recursive19 import norm_features

SEEDS=(11,29,47)
DEPTHS=(1,2,4)
PASS_PRICE=.003

def inputs(x,horizon,eligible):
    # STATE-17 budget fraction is compressed near zero; preserve its scale.
    return norm_features(x)+[min(8,horizon)/8]+[float(i in eligible) for i in range(6)]+[math.log1p(max(0.,x[9])*1500000)/math.log1p(1500000)]

def base_scores(net,x,horizon,depth=1):
    h=encode(net,x,horizon)
    for _ in range(depth):h,q=refine(net,h)
    return q

def correct(model,x,q,mode):
    h=[math.tanh(v) for v in affine(model['inp.weight'],model['inp.bias'],x+q)]
    z=affine(model['out.weight'],model['out.bias'],h)
    return [a+b for a,b in zip(q,z)] if mode=='residual' else z

def scores(base,model,x,horizon,eligible,mode,depth):
    q=base_scores(base,x,horizon); inp=inputs(x,horizon,eligible)
    out=[]
    for _ in range(depth):q=correct(model,inp,q,mode);out.append(q)
    return out
