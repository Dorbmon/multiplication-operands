"""Offline verification for causal changes to the multiplicand's tens digit."""
from inside_plan import scans,transitions,select,metrics,SITES
from scoring import load
import numpy as np

def assess(d,r,key,tag,plans):
    assert d['meta']==r['meta'] and d['rows']==transitions(tag)
    assert d['site']==r['selection']['full']==SITES[key][0]
    assert d['plans']==plans and list(d['plans'])==list(plans)
    v=np.array(d['values'])
    n=len(d['rows'])
    assert v.ndim==3 and v.shape[:2]==(n,2) and np.isfinite(v).all()
    D=((v[:,1]-v[:,0])**2).sum(1)
    assert np.allclose(D,d['delta'],rtol=1e-5,atol=1e-8)
    x=np.array(d['rows'])[:,0]
    assert len(np.unique(x))==(30 if tag=='dev'else 60)
    y=v[:,0]
    total=((y-y.mean(0))**2).sum()
    def residual(t):
        return sum(((y[t==i]-y[t==i].mean(0))**2).sum()for i in np.unique(t))/total
    rem=residual(x%10)
    marginal=1.-residual(x//10)
    out=dict(terms=metrics(d),width=v.shape[-1],n=n,variation=float(total/n),
         tens_effect=float(rem),tens_mean=float(marginal),units_mean=float(1.-rem),
         joint=float(rem-marginal),replicate=float(residual(x)))
    assert out['replicate']<1e-4
    return out

def measure(key,r):
    obj=load(key+'_inside')
    result={'selected':obj['selected']}
    assert obj['selected']==select(obj['dev'])
    for tag in ['dev','test']:
        result[tag]=assess(obj[tag],r,key,tag,scans(SITES[key][0]))
    result['type']=r['meta']['layers'][result['selected']]
    return result

def save(results,table,labels):
    rows=[]
    long=[]
    for k,d in results.items():
        if 'inside' not in d:continue
        r=d['inside']
        t=r['test']
        i=r['selected']
        n=t['terms']
        def row(v):
            a=v['terms']
            return [a[h+str(i)]['error']for h in ('one','omit')]
        rows.append([labels[k],SITES[k][0],i,'Recurrent' if r['type']=='linear_attention'else 'Softmax',
           *[f'{x:.3f}'for x in [t['tens_mean'],t['units_mean'],t['joint'],*row(r['dev']),*row(t)]]])
        for j in range(SITES[k][0]):
            long.append([labels[k],j,*[f"{n[h+str(j)][q]:.3f}"for h in ['one','omit']for q in ['error','parallel']],
                f"{n.get('before'+str(j+1),n['all'])['error']:.3f}"])
    table('series_inside',rows)
    table('series_inside_depth',long)
