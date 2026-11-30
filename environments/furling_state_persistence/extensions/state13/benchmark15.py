"""Train and evaluate frozen STATE-15 router; preserve models and receipts."""
import json,platform
from pathlib import Path
import sklearn
from routing import *
ROOT=Path(__file__).resolve().parent

def main():
    X,Y,roots=collect(); trees=[fit(X,Y,s) for s in (11,29,47)]
    (ROOT/'trees.json').write_text(json.dumps(trees,indent=2))
    out={'python':platform.python_version(),'sklearn':sklearn.__version__,'train_roots':roots,
         'train_rows':len(X),'train_action_labels':len(X)*len(ACTIONS),'model_seeds':[11,29,47],'rows':[]}
    for family in ('mixed','burst'):
        for n in (12,32,48):
            for root in range(3):
                seed=160000+root; es=list(stream(n,seed,96,family)); row={'family':family,'width':n,'seed':seed,'arms':{}}
                for p in (*ACTIONS,'greedy','lookahead','learned'):
                    stats,states=run(n,es,p,trees[0]); stats.update(audit(n,es,states));row['arms'][p]=stats
                for i,tree in enumerate(trees[1:],1):
                    stats,states=run(n,es,'learned',tree);stats.update(audit(n,es,states));row['arms'][f'learned_{i}']=stats
                out['rows'].append(row)
                print(f'{family}/{n}/{root} done',flush=True)
                (ROOT/'receipt.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':main()
