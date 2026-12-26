"""Choose suffix responses and the activation split before loading any model."""
import numpy as np
from plan import SEEDS,SITE,matched,table,development,unpack
NAMES=tuple(f'{k}{i}' for i in range(SITE+1,40) for k in ('A','M'))
DIRECTIONS=('span','rest','line','side')+tuple('random'+str(i)for i in range(len(SEEDS)))
def responses():
    all_=set(NAMES)
    out={'same':all_,'full':all_,'frozen':set(),
         'attention':{k for k in all_ if k[0]=='A'},'mlp':{k for k in all_ if k[0]=='M'}}
    for k in NAMES:
        out['without_'+k]=all_-{k}
        out['only_'+k]={k}
    return np.asarray([[k in v for k in NAMES]for v in out.values()]),list(out)
def project(z,p,index,mean):
    assert mean.shape==(10,512)
    assert np.max(np.abs(mean.mean(0)))<1e-5
    mean=mean-mean.mean(0)
    _,s,q=np.linalg.svd(mean,full_matrices=False)
    assert s[8]>1e-5*s[0] and s[9]<1.e-10*s[0]
    i,j=index.T
    d=z[j]-z[i]
    a=z[i]
    h=p//100
    ray=mean[h[j]]-mean[h[i]]
    ray/=np.linalg.norm(ray,axis=1,keepdims=True)
    line=ray*(d*ray).sum(1,keepdims=True)
    space=d@q[:9].T@q[:9]
    side=space-line
    rest=d-space
    assert np.abs((rest*space).sum(1)).max()<1e-7
    assert np.abs((side*line).sum(1)).max()<1e-7
    assert np.max(abs(rest@mean.T))<1e-8
    assert np.max(abs((side*ray).sum(1)))<1e-6
    vectors=dict(span=space,rest=rest,line=line,side=side)
    for t,seed in enumerate(SEEDS):
        basis=np.linalg.qr(np.random.default_rng(9+seed).standard_normal((512,9)))[0]
        vectors['random'+str(t)]=d@basis@basis.T
    assert tuple(vectors)==DIRECTIONS
    # A single observation supplies the class mean for leading digit 8.
    # Refit using only the other seven classes in the original demonstrations.
    centers=development(unpack(table('original')['obs']['z']))['centers'][:7]
    _,singular,t=np.linalg.svd(centers-centers.mean(0),full_matrices=False)
    assert singular[5]>1e-5 and singular[6]<1e-9
    trial=d@t[:6].T@t[:6]
    vectors.update(refit=trial,residual=d-trial)
    out=dict(same=a,full=z[j])
    for name,value in vectors.items():
        out[name]=a+value
        out[name+'_size']=a+matched(value,d)
    return out

def pieces(z,index,leading):
    i,j=index.T
    base=z[i]
    d=z[j]-base
    v=(d@leading)@leading.T
    n2=(d*d).sum(1,keepdims=True)
    a=(v*v).sum(1,keepdims=True)/n2
    assert (a>=0).all() and (a<=1).all()
    assert np.allclose(d[1::2],-d[::2])
    out={'same':base,'full':z[j],'leading':base+v,'remove':base+d-v,
         'gain':base+a*d,'other':base+(1-a)*d}
    for t,seed in enumerate(SEEDS):
        q=np.random.default_rng(seed+120).standard_normal(d[::2].shape)
        r=np.stack([q,-q],axis=1).reshape(d.shape)
        r-=d*(d*r).sum(1,keepdims=True)/n2
        r/=np.linalg.norm(r,axis=1,keepdims=True)
        x=a*d+np.sqrt(a*(1-a)*n2)*r
        y=d-x
        assert np.allclose(np.sum(x*y,1),0,atol=1.e-6)
        assert np.allclose(np.linalg.norm(x,axis=1),np.linalg.norm(v,axis=1))
        assert np.allclose(np.linalg.norm(y,axis=1),np.linalg.norm(d-v,axis=1))
        out['random'+str(t)]=base+x
        out['reverse'+str(t)]=base+y
    return out
