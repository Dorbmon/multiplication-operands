"""Classify the four distinct arithmetic responses to every left read."""
import json
import numpy as np
from scoring import load
from left_plan import SITES,four,panel,plan

def measure(key,r):
    o=load(key+'_left')
    assert o['meta']==r['meta'] and o['cases']==panel()
    assert o['sites']==SITES[key]==r['fixed']['sites']
    assert o['plan']==json.loads(json.dumps(plan(key)))
    y={k:np.asarray(t)for k,t in o['ids'].items()}
    assert set(y)==set(plan(key))|set('BXYJ')
    assert all(t.shape==(200,4)for t in y.values()) and np.array_equal(y['sham'],y['B'])
    facts=np.array([four(*c)for c in panel()])
    e=np.prod(facts,axis=-1)
    assert (e>=100).all() and np.all(np.diff(np.sort(e//10%10,axis=1),axis=1)>0)
    q=o['meta']
    answer=np.array([[[q['digits'][int(d)]for d in str(p)]+q['nl'] for p in z] for z in e])
    scores={k:(t[:,None,:]==answer).all(2)for k,t in y.items()}
    ok=np.logical_and.reduce([scores[k][:,i]for i,k in enumerate('BXYJ')])
    n,b,m=np.array(panel()).T
    labels=['base','ten','unit','joint']
    def count(t):return {k:int(v)for k,v in zip(labels,t.sum(0))}
    out=dict(n=int(ok.sum()),total=len(ok),left=len(set(n[ok])),arms={},paired={})
    for k,t in scores.items():
        assert np.all(t.sum(1)<=1)
        out['arms'][k]=dict(correct=count(t[ok]),all=count(t),other=int((ok&~t.any(1)).sum()))
    # Paired losses from reading U in the context of the wrong tens.
    for x,z,goal in [('local','U',2),('same_U','T',1),('both','split',3)]:
        a=scores[x][:,goal]
        c=scores[z][:,goal]
        out['paired'][x+'-'+z]=dict(gained=int((ok&a&~c).sum()),lost=int((ok&c&~a).sum()))
    return out
def save(results,table,labels):
    rows=[]
    by_site=[]
    for key,r in results.items():
        if 'left'not in r:continue
        x=r['left']
        for k in ['T','U','both','local','context','split','same_U']:
            p=x['arms'][k]
            rows.append([labels[key],x['n'],{'T':'T','U':'U','both':'T,U','local':'U-local',
                'context':'U-context','split':'T, U-local','same_U':'T, U-context'}[k],
                *p['correct'].values(),p['other'],*p['all'].values()])
        if len(SITES[key])==1:continue
        for prefix,i in zip(['first_','second_',''],[*SITES[key],'Both']):
            a=x['arms']
            by_site.append([labels[key],x['n'],i,*[a[prefix+k]['correct'][f]
                   for k,fields in [('T',['ten']),('U',['unit','joint']),('both',['joint']),
                     ('local',['unit']),('context',['ten']),('split',['joint']),('same_U',['ten'])]
                   for f in fields]])
    table('series_left',rows)
    table('series_left_site',by_site)
