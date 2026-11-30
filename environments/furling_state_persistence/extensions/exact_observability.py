"""Exact finite support observability certificate (standard library only)."""
from fractions import Fraction as F
import json

MASKS=tuple(range(1,16))

def role(s,i): return F(bool(s&(1<<i)),s.bit_count())
def intersect(s,m): return (s&m) or s

def certificate():
    rows=[(f'query/{i}',[role(s,i) for s in MASKS]) for i in range(4)]
    rows += [(f'intersect/{m}/query/{i}',[role(intersect(s,m),i) for s in MASKS]) for m in MASKS for i in range(4)]
    basis={}; selected=[]
    for name,row in rows:
        for k,v in sorted(basis.items()): row=[x-row[k]*y for x,y in zip(row,v)]
        pivot=next((i for i,x in enumerate(row) if x),None)
        if pivot is not None:
            basis[pivot]=[x/row[pivot] for x in row]; selected.append(name)
    assert len(basis)==15
    assert sum(not (s&m) for s in MASKS for m in MASKS)==50
    return {'rows':len(rows),'columns':15,'exact_rank':len(basis),'simplex_affine_dimension':14,'independent_rows':selected,'empty_intersection_cases':50}

if __name__=='__main__': print(json.dumps(certificate(),indent=2))
