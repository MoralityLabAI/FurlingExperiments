"""Fresh roots: fixed mixture fallback versus frozen STATE-16 combined route."""
import json
from followup15 import stress
from routing import run,audit
from benchmark_hybrid16 import run as combined

def main():
    rows=[]
    for n in (24,48,64):
        for root in range(2):
            seed=171000+root;es=list(stress(n,seed,128));old,states=run(n,es,'safe_adaptive');old.update(audit(n,es,states));new=combined(n,es)
            row=dict(width=n,seed=seed,mixture=old,combined=new);rows.append(row);print(row,flush=True)
    with open('prospective16_receipt.json','w') as f:json.dump(rows,f,indent=2)
if __name__=='__main__':main()
