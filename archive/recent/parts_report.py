"""Audit the routes through T before evaluating one U read on held-out products."""
import numpy as np
from scoring import load
from inside_report import assess
from route_parts import plans,two,unpack
from left_plan import panel,four
from inside_plan import SITES

def measure(key,r):
    o=load(key+'_routes_inside')
    assert o['chosen']==two(key)
    spec=plans(SITES[key][0],o['chosen'])
    out={'two':o['chosen']}
    for label in ['dev','test']:
        d=o[label]
        out[label]=assess(d,r,key,label,spec)
        y=unpack(d)
        assert np.isfinite(y).all() and np.array_equal(y[:,:2],d['values'])
        assert np.array_equal(y[:,2:4],y[:,:2])
        delta=y[:,1:2]-y[:,0:1]
        effect=y[:,2:]-y[:,:1]
        err=effect-delta
        saved=np.array(d['stats'])
        t=np.stack([np.sum(z,axis=2,dtype='float64')for z in [err**2,effect**2,delta*effect]],-1)
        assert np.allclose(t,saved,rtol=2e-5,atol=5e-5),np.max(abs(t-saved))
        # In the balanced directed design, reversing the intervention and
        # reversing the contrast implements its complement.
        index={tuple(q):j for j,q in enumerate(d['rows'])}
        reverse=[index[(m,n)]for n,m in d['rows']]
        assert np.array_equal(y[:,0],y[reverse,1])
        def name(i):return 'null' if not i else 'all' if i==31 else 'bits'+str(i)
        idx={k:i+2 for i,k in enumerate(spec)}
        cross={str(i):int(np.any(y[:,idx[name(i)]]!=y[reverse,idx[name(31-i)]],axis=1).sum())for i in range(32)}
        out[label]['reversed']=cross
        assert not sum(cross.values())
    return out

def score(key,r,attribution=None,archive=None):
    d=load(archive or key+('_routes_answer'if attribution is None else '_attribution_answer'))
    assert d['meta']==r['meta'] and d['cases']==panel() and d['site']==SITES[key][0]
    assert d['plans']==(plans(d['site'],two(key))if attribution is None else attribution)
    err=np.array(d['diff'])
    assert err.shape==(200,2) and np.isfinite(err).all()and (err>=0).all()
    ids={k:np.array(v)for k,v in d['ids'].items()}
    assert set(ids)==set(d['plans'])|{'B','X','Y','J','sham','actual','pair'}
    assert all(t.shape==(200,4) for t in ids.values())
    q=d['meta']
    def desired(x):
        return [q['digits'][int(i)]for i in str(x)]+q['nl']
    ans=np.array([[desired(n*b)for n,b in four(*row)]for row in d['cases']])
    scores={k:(v[:,None,:]==ans).all(-1)for k,v in ids.items()}
    ok=np.logical_and.reduce([scores[k][:,j]for j,k in enumerate('BXYJ')])
    assert np.array_equal(ids['B'],ids['sham'])
    rec=dict(n=int(ok.sum()),total=len(ok),arms={},mean=err.mean(0).tolist(),max=err.max(0).tolist(),
          same_base=int((ids['B']==ids['null']).all(1).sum()),same_target=int((ids['actual']==ids['all']).all(1).sum()))
    full=scores['actual'][:,1]
    for k,y in scores.items():
        x=y[:,1]
        rec['arms'][k]=dict(correct=int((ok&x).sum()),raw=int(x.sum()),base=int((ok&y[:,0]).sum()),
                retained=int((ok&full&x).sum()),other=int((ok&~y.any(1)).sum()))
    return rec

ROWS={'actual':'Natural U','pair':'Natural T and U','null':'No change','all':'All routes',
      'bits7':'Convolution','bits8':'Recurrence','bits16':'Softmax',
      'bits1':'Conv. query','bits2':'Conv. key','bits4':'Conv. value','bits27':'Omit conv. value',
      'bits15':'Omit softmax','bits23':'Omit recurrence','bits24':'Omit convolution',
      'one_all':'Top block','two_all':'Top two blocks','two_conv':'Their convolution',
      'two_value':'Their conv. value','two_state':'Their recurrence'}
def save(results,table,labels):
    keys=[k for k,d in results.items()if 'route_answers'in d]
    if not keys:return
    def cells(k,name):
        d=results[k]
        a=d['route_answers']['arms'][name]
        v=d['route_parts']['test']['terms'].get(name)
        return ['--' if v is None else f"{v['error']:.3f}",a['correct'],a['base'],a['raw']]
    table('series_parts',[[title]+sum([cells(k,name) for k in keys],[])for name,title in ROWS.items()])
