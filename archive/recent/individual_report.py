"""Test the role of one selected expert for free generation and selected histories."""
import json
from pathlib import Path
import numpy as np
from individual_plan import EXPERT,arms,setups
from panel import sample
from scoring import load

def count(q):return int(np.count_nonzero(q))
def score(t,meta):
    assert t['meta']==meta
    rows=t['cases']
    assert rows==list(map(list,sample('test')))[:len(rows)]
    plan=setups()
    assert t['plan']==json.loads(json.dumps(plan))and t['arms']==json.loads(json.dumps(arms()))
    n,b,d=np.array(rows).T
    digits=meta['digits']
    def solution(x):return np.array([[digits[int(t)]for t in str(i)]+meta['nl']for i in x])
    old,goal=solution(n*b),solution(n*d)
    def cat(label):
        keys=t['parts'][0][label]
        return {k:np.concatenate([p[label][k]for p in t['parts']])for k in keys}
    ids=cat('ids')
    weights=cat('weight')
    logits=cat('logits')
    names={g+'_'+k for k in arms()for g in plan}
    assert set(weights)==names and set(ids)==set(logits)==names|{'clean','target'}
    for name,z in ids.items():
        assert z.shape==old.shape and np.all(z>=0)
        l=logits[name]
        assert l.shape==(*z.shape,10) and np.isfinite(l).all()
        digit=np.isin(z,digits)
        assert np.array_equal(z[digit],np.array(digits)[l[digit].argmax(1)])
        if name in names:
            w=weights[name]
            assert w.shape==z.shape and np.all((w>=0)&(w<=1))
    ok=(ids['clean']==old).all(1)&(ids['target']==goal).all(1)
    x,ix=np.unique(n[ok],return_inverse=True)
    sizes=np.bincount(ix)
    draws=np.random.default_rng(1154).multinomial(len(x),np.ones(len(x))/len(x),10000)
    def difference(a,b):
        v=a.astype(int)-b.astype(int)
        change=np.bincount(ix,weights=v[ok])
        return dict(gained=count(ok&(v>0)),lost=count(ok&(v<0)),
               interval=np.quantile((draws@change)/(draws@sizes),[.025,.975]).tolist())
    out=dict(N=len(ok),n=count(ok),left=len(x),groups={})
    for group in plan:
        key=group+'_'
        for z in [ids,logits]:assert np.array_equal(z[key+'sham'],z['clean'])
        assert np.array_equal(logits[key+'hold_e'][:,0],logits[key+'hold_135'][:,0])
        assert np.array_equal(logits[key+'only_e'][:,0],logits[key+'only_135'][:,0])
        assert np.array_equal(logits[key+'only_later'][:,0],logits[key+'hold_all'][:,0])
        assert np.array_equal(logits[key+'hold_later'][:,0],logits[key+'read'][:,0])
        groupdata=out['groups'][group]=dict(arms={},comparisons={})
        hit={k:(ids[key+k]==goal).all(1)for k in arms()}
        for k,(_,route,_,_)in arms().items():
            w=weights[key+k]
            assert np.array_equal(w[:,0],weights[key+('read'if route else 'sham')][:,0])
            selected=(w>0)
            groupdata['arms'][k]=dict(first=count(ok&(ids[key+k][:,0]==goal[:,0])),
                exact=count(ok&hit[k]),base=count(ok&(ids[key+k]==old).all(1)),raw=count(hit[k]),
                kept=count(ok&hit[k]&hit['read']),lost=count(ok&~hit[k]&hit['read']),
                gain=count(ok&hit[k]&~hit['read']),selected=selected[ok].sum(0).tolist(),
                mean=w[ok].mean(0).tolist())
        for i,j in [('read','hold_135'),('read','hold_e'),('read','hold_later'),('only_135','hold_all'),
                    ('insert_135','insert_all'),('only_e','only_later'),('read','hold_63'),('read','hold_86')]:
            groupdata['comparisons'][i+'-'+j]=difference(hit[i],hit[j])
    return out

def evaluate(meta,partial=False):
    if partial and not (Path(__file__).parent/'data/q4_individual.json.gz').exists():return {}
    t=load('q4_individual')
    assert len(t['cases'])==200
    return score(t,meta)

def save(info,table):
    if not info:return
    names=dict(read='Value edit',sham='Sham',hold_all='Hold M32',hold_135='Hold 135',hold_e='Hold 135 at E',
      hold_later='Hold 135 later',hold_63='Hold 63',hold_86='Hold 86',only_135='Only 135',
      only_e='Only 135 at E',only_later='Only 135 later',insert_all='Give M32',insert_135='Give 135')
    assert set(names)==set(arms())
    rows=[]
    for k,name in names.items():
        row=[name]
        for m in info['groups'].values():
            q=m['arms'][k]
            row+=[q[t] for t in ('first','exact','kept','raw')]+q['selected']
        rows.append(row)
    table('q4_expert_free',rows)
