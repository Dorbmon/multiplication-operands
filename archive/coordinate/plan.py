"""Low-dimensional changes to the key and value of the equals sign."""
import sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent))
from recent.panel import DEV,EXCLUDE,continuations
FEATURES=('p','tens','high','carry','low','n','right','units')
PCA=(1,2,4,8)
CONTROL=tuple(range(5))
DIM=192

def grid():
    return [(n,b)for n in range(10,100) for b in range(1,10) if n*b>=100 and (n,b)not in EXCLUDE]

def features(facts):
    n,b=np.asarray(facts).T
    a,u=divmod(n,10)
    return dict(p=n*b,tens=n*b//10,high=a*b,carry=u*b//10,low=u*b,n=n,right=b,units=u)

def norm(x):return np.sqrt(np.sum(x*x,axis=-1,keepdims=True))

def within(x,h):
    z=x.astype(float).copy()
    for k in np.unique(h):z[h==k]-=x[h==k].mean(axis=0)
    return z

class Fit:
    """One direction per generated first digit, fitted on ordinary prompts."""
    def __init__(self,facts,data):
        y=np.asarray(data,dtype=np.float64)
        x=features(facts)
        h=x['p']//100
        assert y.shape==(215,DIM) and np.isfinite(y).all() and set(h)==set(range(1,9))
        assert all(n//10 in DEV for n,_ in facts)
        self.facts=facts
        self.size=np.bincount(h,minlength=10)
        group=within(y,h).reshape(len(y),3,-1)
        self.scale=np.sqrt((group**2).sum(2).mean(0)).repeat(64)
        assert np.all(self.scale>0)
        y=y/self.scale
        self.center=np.stack([y[h==j].mean(0)if j in h else y.mean(0)for j in range(10)])
        pools=within(y,h)
        self.axes={}
        self.betas={}
        self.intercept={}
        rng=np.random.default_rng(60713)
        for key,z in x.items():
            pooled=within(z,h)
            common=pooled@pools/(pooled@pooled)
            coefficients=[common]
            means=[z.mean()]
            for j in range(1,10):
                k=(h==j)
                d=pooled[k]
                a=d@pools[k]/(d@d)if d@d>0 else common
                coefficients.append(a)
                means.append(z[k].mean()if k.any() else z.mean())
            v=np.stack(coefficients)
            assert np.min(norm(v))>1e-12
            self.axes[key]=(v/norm(v))[:,None]
            self.betas[key]=v
            self.intercept[key]=np.asarray(means)
        self.axes['pooled']=np.repeat(self.axes['p'][:1],10,0)
        for j in CONTROL:
            u=rng.normal(size=(10,DIM))
            self.axes['random'+str(j)]=(u/norm(u))[:,None]
        # Components are ordered by singular value. Row signs cancel.
        def principal(t):return np.linalg.svd(t,full_matrices=False)[2][:max(PCA)]
        g=principal(pools)
        leading=np.stack([principal(pools[h==i])if self.size[i]>max(PCA)else g for i in range(10)])
        for n in PCA:self.axes['pc'+str(n)]=leading[:,:n]
        for q in self.axes.values():
            assert np.allclose(q@q.swapaxes(1,2),np.eye(q.shape[1]),atol=1e-8)

    def projected(self,delta,h,name):
        q=self.axes[name][h]
        x=np.asarray(delta,dtype=float)/self.scale
        return np.einsum('ni,nki,nkj->nj',x,q,q)*self.scale

    def decoded(self,data,h,name):
        x=np.asarray(data,dtype=float)/self.scale-self.center[h]
        b=self.betas[name][h]
        return self.intercept[name][h]+np.sum(x*b,1)/np.sum(b**2,1)

    def changes(self,rows,h,actual,approx):
        assert actual.shape==approx.shape==(len(rows),DIM)
        n,b,d=np.array(rows).T
        x=features(np.stack([n,b],1))
        z=features(np.stack([n,d],1))
        shifts={}
        for label,delta in [('natural',actual),('graph',approx)]:
            shifts[label]=delta
            for key in self.axes:
                v=self.projected(delta,h,key)
                shifts[label+'_'+key]=v
                if key in ('p','high','pc1','pc4') or key.startswith('random'):
                    shifts[label+'_omit_'+key]=delta-v
                if key=='p':
                    shifts[label+'_reverse']=-v
                    for j,group in enumerate(('K0','K1','V')):
                        mask=np.arange(DIM)//64==j
                        shifts[label+'_'+group]=v*mask
                        shifts[label+'_other_'+group]=v*(~mask)
                    for j in CONTROL:
                        q=self.axes['random'+str(j)][h,0]
                        s=self.axes['p'][h,0]
                        dot=((delta/self.scale)*s).sum(1,keepdims=True)
                        shifts[label+'_matched'+str(j)]=self.scale*q*dot
        for key in FEATURES:
            shifts['oracle_'+key]=(z[key]-x[key])[:,None]*self.betas[key][h]*self.scale
        return shifts
