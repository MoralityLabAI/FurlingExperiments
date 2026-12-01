"""Policy-relative four-event teacher and grouped prospective evaluation."""
import json,random,time,sys,argparse
from fractions import Fraction as F
from pathlib import Path
from collections import Counter
from select25 import Selector
from group24 import Grouped, Reads
from resource17 import Diagram, Event, Ledger, push, tv, ResourceLimit, STEP_TICKS, STEP_MIX_ATTEMPTS
ROOT=Path(__file__).resolve().parent
PRICE=1/5000
READ_PRICE=1/50000
HORIZON=4
POLICIES=('state24','greedy','small','learned','guarded','teacher')


def fixture(seed,width):
    r=random.Random(seed);a=Diagram(width);p={a.full:F(1)};order=list(range(width-1));r.shuffle(order)
    rare=order[:5];other=order[5:9]
    for j,bit in enumerate(rare+other):
        rate=1-F(r.choice((1,2,3,4,5)),256) if j<5 else F(r.choice((1,2,3)),4)
        e=Event('intersect',a.full^(1<<bit),rate);a.step(e);p=push(p,e,a.full)
    assert a.explicit()==p;a.turn=0
    family=seed%3
    if family==0:groups=[[rare[i]] for i in range(4)]
    elif family==1:groups=[[rare[i],rare[(i+1)%4]] for i in range(4)]
    else:groups=[[rare[0]],[rare[0],rare[1]],[rare[2],rare[3]],[rare[4]]]
    masks=[a.full^sum(1<<b for b in g) for g in groups]
    # Some episodes revisit only a subset of maps; others repeatedly cycle.
    events=[Event('intersect',masks[i%4] if i<4 or seed%2==0 else r.choice(masks),F(r.choice((1,2,3)),4)) for i in range(20)]
    budget=(350,700,1400,2800)[(seed//3)%4]
    return a,p,events,budget


def counterfactual(ctrl,events,remaining,actions,xs,proposal,ledger,rd):
    out=[]
    for m in actions:
        lg=Ledger(ledger.remaining(),mixture_attempts=ledger.mixture_attempts)
        read=Reads(rd.limit-rd.used)
        b,p,rs=proposal(m,lg,read)
        ticks=lg.used;reads=read.used;done=0;first=b is not None
        if first:
            done=1;c=Selector(b,'greedy',read_cap=ctrl.read_cap-ctrl.reads-rd.used-read.used);c.pending=p
            for e in events[1:HORIZON]:
                nxt,l,_,info=c.step(e,remaining-ticks);ticks+=l.used
                if nxt is None:break
                done+=1
            reads+=c.reads
        value=done-PRICE*ticks-READ_PRICE*reads
        out.append(dict(action=m,x=xs[m],value=value,done=done,ticks=ticks,reads=reads,first=first))
    return out


def run(seed,width,policy,model=None,collect=False):
    a,p,events,budget=fixture(seed,width);ticks=audits=0;err=F(0);mx=F(0);counts=Counter();labels=[];idx=0;decisions=0;teacher_ticks=teacher_reads=0
    def hook(ctrl,e,actions,xs,proposal,lg,rd,order):
        nonlocal teacher_ticks,teacher_reads
        if len(actions)<2:return order
        vals=counterfactual(ctrl,events[idx:idx+HORIZON],budget-ticks,actions,xs,proposal,lg,rd)
        labels.append(dict(seed=seed,width=width,turn=idx+1,greedy=order[0],order=list(order),actions=vals))
        teacher_ticks+=sum(v['ticks'] for v in vals);teacher_reads+=sum(v['reads'] for v in vals)
        if policy=='teacher':return sorted(actions,key=lambda m:(-next(v['value'] for v in vals if v['action']==m),order.index(m)))
        return order
    c=Grouped(a) if policy=='state24' else Selector(a,policy,model,hook=hook if collect or policy=='teacher' else None)
    start=time.perf_counter()
    for idx,e in enumerate(events):
        b,l,_,info=c.step(e,budget-ticks);ticks+=l.used;counts[info['kind']]+=1;decisions+=info.get('decision',False)
        assert ticks<=budget and c.reads<=c.read_cap and l.used<=STEP_TICKS and l.mixture_attempts<=STEP_MIX_ATTEMPTS
        if b is None:break
        p=push(p,e,a.full);d=tv(p,b.explicit(4096));assert d<=b.bound<=b.budget;err=max(err,d);mx=max(mx,b.bound);audits+=1
    return dict(seed=seed,width=width,policy=policy,budget=budget,completed=c.state.turn,total=len(events),ticks=ticks,reads=c.reads,decisions=decisions,audits=audits,max_tv=float(err),max_bound=float(mx),counts=dict(counts),seconds=time.perf_counter()-start,teacher_ticks=teacher_ticks,teacher_reads=teacher_reads,labels=labels)


def collect(split):
    roots=range(197000,197012) if split=='train' else range(198000,198008)
    widths=(12,16) if split=='train' else (12,24)
    out=[]
    for seed in roots:
        for width in widths:
            row=run(seed,width,'greedy',collect=True);out.append(row)
            print(split,seed,width,row['completed'],len(row['labels']),flush=True)
            (ROOT/f'collect25_{split}.json').write_text(json.dumps(out))


def fit():
    from sklearn.tree import DecisionTreeRegressor
    train=json.loads((ROOT/'collect25_train.json').read_text());test=json.loads((ROOT/'collect25_test.json').read_text())
    data=[r for episode in train for r in episode['labels']];hold=[r for episode in test for r in episode['labels']]
    x=[v['x'] for r in data for v in r['actions']];y=[v['value'] for r in data for v in r['actions']]
    t=DecisionTreeRegressor(max_depth=5,min_samples_leaf=8,random_state=25).fit(x,y).tree_
    tree=dict(left=t.children_left.tolist(),right=t.children_right.tolist(),feature=t.feature.tolist(),threshold=t.threshold.tolist(),value=t.value[:,0,0].tolist())
    (ROOT/'tree25.json').write_text(json.dumps(tree))
    from select25 import predict
    def measure(rows):
        g=l=s=0.;better=worse=0;choices=0;dif=0
        for r in rows:
            vals=r['actions'];best=max(v['value'] for v in vals);vg=next(v for v in vals if v['action']==r['greedy']);vl=max(vals,key=lambda v:(predict(tree,v['x']),-r['order'].index(v['action'])));g+=best-vg['value'];l+=best-vl['value'];s+=best-min(v['value'] for v in vals);choices+=vl['action']!=vg['action'];better+=vl['value']>vg['value']+1e-10;worse+=vl['value']<vg['value']-1e-10;dif+=best>vg['value']+1e-10
        return dict(states=len(rows),actions=sum(len(r['actions']) for r in rows),greedy_regret=g/max(1,len(rows)),learned_regret=l/max(1,len(rows)),greedy_suboptimal=dif,learned_changed=choices,better=better,worse=worse,mean_range=s/max(1,len(rows)))
    out=dict(train=measure(data),test=measure(hold),nodes=len(tree['left']))
    (ROOT/'fit25.json').write_text(json.dumps(out,indent=2));print(out)


def evaluate():
    model=json.loads((ROOT/'tree25.json').read_text());guard=json.loads((ROOT/'guard25.json').read_text());out=[]
    for seed in range(199000,199006):
        for width in (16,32):
            for policy in POLICIES:
                r=run(seed,width,policy,guard if policy=='guarded' else model);out.append(r);print(seed,width,policy,r['completed'],r['ticks'],r['reads'],flush=True)
                (ROOT/'eval25.json').write_text(json.dumps(out))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('phase',choices=('train','test','fit','eval'));a=p.parse_args()
    if a.phase in ('train','test'):collect(a.phase)
    elif a.phase=='fit':fit()
    else:evaluate()
