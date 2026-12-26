"""Projection and gain controls, return the additive high and low term changes."""
import numpy as np
from split_plan import SEEDS,name
ARMS=('coded','gain','inside','along','side','reflect','average')
def specs():
    for off in range(2):
        for s in SEEDS:
            for key in ARMS:yield key,s,off
def operators(bases,fit):
    table=np.asarray(bases['table'])
    span=np.asarray(bases['span'])
    total=table[None]-table[:,None]
    energy=(total*total).sum(-1)
    all_changes={}
    for key,s,off in specs():
        if key in ('gain','coded'):
            q=np.asarray(fit['fits'][name(key,s,off)]['final'])
            if key=='gain':v=total[:,:,None,None,:]*q[None,None,:,:,None]
            else:v=np.einsum('ijc,thcr,thdr->ijthd',total,q,q,optimize=True)
        else:
            q=np.asarray(bases['fits'][name('timed',s,off)]['final'])
            high=np.einsum('ijc,thcr,thdr->ijthd',total,q,q,optimize=True)
            inside=high@span@span.T
            assert np.allclose(high@span,inside@span,atol=1e-6)
            d=total[:,:,None,None,:]
            along=d*(d*high).sum(-1,keepdims=True)/np.maximum(energy[:,:,None,None,None],1e-12)
            mean=d*(d*high).sum((0,1,4))[None,None,:,:,None]/energy.sum()
            v=dict(inside=inside,along=along,side=mean+inside-along,
                   reflect=2*inside-high,average=mean)[key]
        assert v.shape==(9,9,3,2,64) and np.allclose(v+v.swapaxes(0,1),0)
        all_changes[name(key,s,off)]=v
    return all_changes
