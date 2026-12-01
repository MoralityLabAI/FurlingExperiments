"""Retry-matched controls and frozen-router fresh workload stress."""
import json,random
from pathlib import Path
from routing import *
ROOT=Path(__file__).resolve().parent

def stress(n,seed,length):
    rng=random.Random(seed); full=(1<<n)-1
    for i in range(length):
        # Longer correlated bursts, no forced resets after initial point.
        if i%20<12:
            bits=rng.sample(range(n-1),rng.randint(1,min(4,n-1)))
            yield Event('intersect',full^sum(1<<j for j in bits),F(rng.choice((1,2,3)),4))
        else:
            op=rng.choices(OPS,weights=(4,5,1))[0]
            yield Event(op,rng.randrange(1,full+1),F(rng.choice((0,1,2,3,4)),4))

def main():
    tree=json.loads((ROOT/'trees.json').read_text())[0]; first=json.loads((ROOT/'receipt.json').read_text()); out={'retry_controls':[],'stress':[]}
    for row in first['rows']:
        n,seed,family=row['width'],row['seed'],row['family'];es=list(stream(n,seed,96,family)); results={}
        for p in ('safe_hybrid','safe_adaptive','safe_branch'):
            stats,states=run(n,es,p);stats.update(audit(n,es,states));results[p]=stats
        out['retry_controls'].append({'family':family,'width':n,'seed':seed,'arms':results})
    for n in (24,48,64):
        for root in range(3):
            seed=170000+root;es=list(stress(n,seed,128));results={}
            for p in ('safe_hybrid','safe_adaptive','safe_branch','learned','greedy','lookahead'):
                stats,states=run(n,es,p,tree);stats.update(audit(n,es,states));results[p]=stats
            out['stress'].append({'width':n,'seed':seed,'arms':results});print(n,root,flush=True)
            (ROOT/'followup_receipt.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
