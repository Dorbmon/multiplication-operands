"""Score all table-only computations, accepting exactly one product and newline."""
import json
import numpy as np
from fixed_plan import SITES,BACKGROUNDS,grid,plan
from scoring import load

def measure(k,r):
    o=load(k+'_fixed')
    assert o['meta']==r['meta'] and o['cases']==grid()
    assert o['sites']==SITES[k] and r['selection']['full']==o['sites'][0]
    if k!='q25':assert r['mlp']==o['sites'][1]
    assert (o['backgrounds'],o['plan'])==tuple(json.loads(json.dumps([BACKGROUNDS,plan(k)])))
    n,d=np.asarray(o['cases']).T
    labels=o['meta']['digits']
    nl=o['meta']['nl']
    ids={k:np.asarray(t)for k,t in o['ids'].items()}
    assert set(ids)=={'native'}|{a+'_'+v for a in BACKGROUNDS for v in plan(k)}
    assert all(v.shape==(len(n),4)for v in ids.values())
    def valid(z,values):
        tokens=[[labels[int(q)]for q in str(v)]+nl for v in values]
        return np.array([list(y[:len(t)])==t for y,t in zip(z,tokens)])
    long=n*d>=100
    ok={key:valid(y,n*d)for key,y in ids.items()}
    def stats(x):
        return dict(all=int(x.sum()),three=int(x[long].sum()),two=int(x[~long].sum()),
            native=int((x&ok['native']).sum()),errors=np.flatnonzero(~x).tolist())
    out=dict(sites=o['sites'],arms={key:stats(x)for key,x in ok.items()},single={},both={},disagree={})
    for name,(a,b) in BACKGROUNDS.items():
        null=ids[name+'_null']
        assert np.array_equal(null,ids[name+'_sham'])
        assert np.all(null==null[:1])
        out['single'][name]=dict(base=bool(valid(null[:1],[a*b])[0]),left=int(valid(ids[name+'_left'],n*b).sum()),
                        right=int(valid(ids[name+'_right'],a*d).sum()))
    for label in plan(k):
        x,y=(ok[key+'_'+label]for key in BACKGROUNDS)
        out['both'][label]=stats(x&y)
        out['disagree'][label]=int((x!=y).sum())
    return out

def save(measures,table,labels):
    rows=[]
    for k,r in measures.items():
        if 'fixed'not in r:continue
        d=r['fixed']
        for name,entry in BACKGROUNDS.items():
            q=d['single'][name]
            def score(h,field='all'):
                a=d['arms'].get(name+'_'+h)
                return '--'if a is None else a[field]
            rows.append([labels[k],r'$%d\times%d$'%entry,d['arms']['native']['all'],q['left'],q['right'],
                score('pair'),score('pair','three'),score('first'),score('second'),score('mean'),score('add'),d['both']['pair']['all']])
    table('series_fixed',rows)
