"""Fresh-root replication after fixing STATE-14 adaptive recoding."""
import json, time
from mixture import *
from hybrid import Hybrid
from benchmark_mixture import stream,execute


def run():
    rows=[]
    for n in (24,48,64):
        for root in range(4):
            es=stream(n,20261301+root,256); full=(1<<n)-1;p={full:F(1)};refs=[]
            for e in es:
                q=push(p,e,full)
                if len(q)>8192: break
                refs.append(q);p=q
            row={'width':n,'root':root,'reference_turns':len(refs)}
            for name,make in [('state13',lambda:Hybrid(n,F(1,100),sparse_cap=128,merge_cap=64)),('mixture',lambda:Mixture(n,F(1,100),components=32,cells=2048,merge_cap=64)),('adaptive',lambda:Mixture(n,F(1,100),components=32,cells=2048,merge_cap=64,route='adaptive'))]:
                row[name]=execute(make(),es);a=make();checks=0;error=F(0);missing=0
                for e,p in zip(es,refs):
                    try:a.step(e)
                    except ResourceLimit:break
                    try:q=a.explicit(32768) if isinstance(a,Mixture) else a.exact_representation(32768)
                    except ResourceLimit:missing+=1;continue
                    d=tv(q,p);assert d<=a.bound<=F(1,100);error=max(error,d);checks+=1
                row[name].update(audits=checks,max_tv=float(error),unavailable=missing)
            rows.append(row)
    return {'frozen_policy':'2x cell saving, enumeration upper bound 1024','length':256,'rows':rows}
if __name__=='__main__':print(json.dumps(run(),indent=2,sort_keys=True))
