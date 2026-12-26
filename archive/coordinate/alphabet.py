"""A finite alphabet for E on the common-hundreds panel."""
import numpy as np
from plan import DEV,grid,Fit
BITS=(1,2,3,4)

def centers(ordinary):
    train=[(n,b)for n,b in grid()if n//10 in DEV]
    fit=Fit(train,ordinary)
    h=np.prod(train,axis=1)//100
    z=np.abs(fit.decoded(ordinary,h,'p')-fit.intercept['p'][h])
    out={}
    for b in BITS:
        bins=2**(b-1)
        edges=np.quantile(z,np.arange(1,bins)/bins)
        ids=np.searchsorted(edges,z,side='right')
        size=[float(z[ids==i].mean())for i in range(bins)]
        assert np.isfinite(size).all() and sorted(size)==size
        out[str(b)]=dict(edges=edges.tolist(),size=size)
    return out

def compress(plan,x,b):
    spec=plan[str(b)]
    ix=np.searchsorted(spec['edges'],np.abs(x),side='right')
    answer=np.where(x>=0,1.,-1.)*np.asarray(spec['size'])[ix]
    assert len(np.unique(answer))<=2**b
    return answer

def options(plan,actual,predicted=None,rows=None):
    magnitude=plan['1']['size'][0]
    out=dict(mean=np.zeros_like(actual),old=actual,positive=np.full_like(actual,magnitude),
             negative=np.full_like(actual,-magnitude))
    if predicted is None:predicted=actual
    else:
        n,b,d=np.array(rows).T
        out['sign_change']=magnitude*np.sign(d-b)
        out['input_base']=compress(plan,actual,1)
    out['full']=predicted
    for bit in BITS:
        a=compress(plan,predicted,bit)
        out['b'+str(bit)]=a
        out['r'+str(bit)]=-a
    return out
