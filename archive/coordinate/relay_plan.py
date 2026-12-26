"""Selection rules for changes at the equals sign in the six-MLP graph."""
import numpy as np
from mix_plan import WIDTH,SEEDS
LAYERS=tuple(range(16,22))
SIZES=tuple(2**k for k in range(13))+(WIDTH,)
IMPACTS=('gradient','change')
MODES=('gate','up','direct','skip','hidden','visible')
EDGE_MODES=('only2021','through20','except20','omit2021','only20','only21','none','leading20','omit_leading20')
def stable(x):return np.argsort(-x,kind='stable')
def rank(data):
    result={}
    for k in IMPACTS:
        z=np.array(data[k])
        assert z.shape==(len(LAYERS),WIDTH)and np.isfinite(z).all() and np.all(z>=0)
        result[k]=np.argsort(-z,kind='stable',axis=1)
    return result

def selection(error):
    assert len(error)==len(SIZES)
    return next(w for w,r in zip(SIZES,error)if r<=.25)

def choices(data,w):
    ranks=rank(data)
    order=ranks['gradient']
    assert 0<w<=WIDTH
    def mask(idx,n):
        p=np.zeros_like(idx,dtype=bool)
        np.put_along_axis(p,idx[:,:n],True,1)
        return p
    all_mask=mask(order,WIDTH)
    out={'full':all_mask}
    for n in SIZES:
        u=mask(order,n)
        out['keep'+str(n)]=u
        out['drop'+str(n)]=~u
    global_rank=stable(np.asarray(data['gradient']).ravel())
    global_mask=np.zeros_like(global_rank,dtype=bool)
    global_mask[global_rank[:w*len(LAYERS)]]=True
    out['global']=global_mask.reshape(order.shape)
    out['change']=mask(ranks['change'],w)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        out['random'+str(seed)]=mask(rng.permuted(order,axis=1),w)
    for j in range(len(LAYERS)-1):
        m=np.zeros_like(order,dtype=bool)
        m[j:j+2]=True
        out['pair'+str(j+16)]=m
        out['nopair'+str(j+16)]=~m
    for j in (20,21):
        for k in SIZES:
            m=all_mask.copy()
            m[j-16]=mask(order,k)[j-16]
            out['at'+str(j)+'_'+str(k)]=m
            if k in (1,4,16,32,64,256):
                m=m.copy()
                m[j-16]=~m[j-16]
                out['restore'+str(j)+'_'+str(k)]=m
    return out
