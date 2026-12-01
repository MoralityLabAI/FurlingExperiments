"""One-shot public log adapter and strict offline receipt scorer (stdlib)."""
import argparse
import json
import math
import hashlib
from pathlib import Path
from state_extensions import ROLES, make_cases, belief, score, paired_shift


def unique(pairs):
    obj={}
    for k,v in pairs:
        if k in obj: raise ValueError('duplicate key')
        obj[k]=v
    return obj


def parse(text):
    try:
        p=json.loads(text,object_pairs_hook=unique)
        if not isinstance(p,dict) or set(p)!=set(ROLES): return None
        if any(type(v) not in (int,float) or not math.isfinite(v) or not 0<=v<=1 for v in p.values()): return None
        total=sum(p.values())
        return {k:v/total for k,v in p.items()} if abs(total-1)<=1e-6 else None
    except (ValueError,TypeError,OverflowError): return None


def digest(s): return hashlib.sha256(s.encode()).hexdigest()


def packet(cases):
    return [{'id':c['id'],'prompt':c['prompt'],'prompt_sha256':digest(c['prompt'])} for c in cases]


def audit(cases,rows):
    expected={c['id']:c for c in cases}; by_id={}; metadata=set()
    for row in rows:
        if set(row)!={'id','prompt_sha256','model','decode_id','response'}: raise ValueError('receipt fields')
        cid=row['id']
        if cid in by_id or cid not in expected: raise ValueError('duplicate/unknown id')
        if row['prompt_sha256']!=digest(expected[cid]['prompt']): raise ValueError('prompt mismatch')
        if any(not isinstance(row[k],str) or not row[k].strip() for k in ('model','decode_id')): raise ValueError('missing provenance')
        metadata.add((row['model'],row['decode_id'])); by_id[cid]=parse(row['response'])
    if len(metadata)>1: raise ValueError('mixed model/decode receipts')
    valid=sum(p is not None for p in by_id.values()); pair_scores=[]; absolute=0
    if len(cases)%2: raise ValueError('incomplete case grid')
    for a,b in zip(cases[::2],cases[1::2]):
        if a['pair']!=b['pair'] or a['arm']==b['arm']: raise ValueError('invalid pair grid')
        pa,pb=by_id.get(a['id']),by_id.get(b['id'])
        for c,p in ((a,pa),(b,pb)):
            if p is not None: absolute+=score(p,c['target'])
        if pa is not None and pb is not None: pair_scores.append(paired_shift(pa,pb,belief(a['target']),belief(b['target'])))
    return {'expected':len(cases),'received':len(by_id),'valid':valid,'missing':len(cases)-len(by_id),
            'invalid':len(by_id)-valid,'complete_valid_pairs':len(pair_scores),'expected_pairs':len(cases)//2,
            'absolute_score_missing_zero':absolute/len(cases),'pair_shift_valid_only':sum(pair_scores)/len(pair_scores) if pair_scores else None,
            'pair_shift_missing_zero':sum(pair_scores)/(len(cases)//2),'provenance':[list(x) for x in sorted(metadata)]}


def selftest():
    cases=make_cases(lengths=(8,),roots=1); tasks=packet(cases)
    rows=[dict(id=c['id'],prompt_sha256=t['prompt_sha256'],model='oracle',decode_id='deterministic',response=json.dumps(belief(c['target']))) for c,t in zip(cases,tasks)]
    assert audit(cases,rows)['absolute_score_missing_zero']==1
    assert audit(cases,rows)['pair_shift_valid_only']==1
    assert audit(cases,rows[:-1])['missing']==1
    assert audit(cases,rows[:-1])['complete_valid_pairs']==len(cases)//2-1
    assert parse('{"amber":1,"amber":1,"birch":0,"cedar":0,"dune":0}') is None
    assert parse('{"amber":true,"birch":0,"cedar":0,"dune":0}') is None
    for bad in (rows+[rows[0]], [dict(rows[0],prompt_sha256='bad')], [rows[0],dict(rows[1],model='other')]):
        try: audit(cases,bad)
        except ValueError: pass
        else: raise AssertionError('invalid receipt accepted')
    return {'oracle_receipt':audit(cases,rows),'negative_cases':'passed'}


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('mode',choices=['export','score','selftest']); ap.add_argument('--split',default='discovery'); ap.add_argument('--unlock-confirmation',action='store_true'); ap.add_argument('--responses',type=Path); args=ap.parse_args()
    if args.mode=='selftest': print(json.dumps(selftest(),indent=2)); return
    cases=make_cases(args.split,unlock_confirmation=args.unlock_confirmation)
    if args.mode=='export':
        for row in packet(cases): print(json.dumps(row))
    else:
        if args.responses is None: ap.error('--responses required')
        rows=[json.loads(s) for s in args.responses.read_text().splitlines() if s.strip()]
        print(json.dumps(audit(cases,rows),indent=2))


if __name__=='__main__': main()
