"""Evaluate the digit-conditioned prediction using only 128 numbers from E."""
import numpy as np
HEADS=(0,3,4,6)
def compact(x):return np.concatenate([x[:,:64],x[:,128:]],1)
def predict(bank,state,digit,mode='full'):
    h=np.asarray(digit,dtype=int)-1
    assert np.all((0<=h)&(h<9))
    def values(k):return np.asarray(bank[k])[h]
    key,value=np.split(np.asarray(state,dtype=float),2,axis=1)
    assert key.shape==(len(h),64)
    if mode in ('value','flat'):key=np.broadcast_to(bank['mean'][:64],key.shape)
    if mode in ('key','flat'):value=np.broadcast_to(bank['mean'][64:],value.shape)
    score=(values('query')*key[:,None,:]).sum(-1)-values('others')
    weight=1/(1+np.exp(-score))
    response=np.einsum('bk,hkt->bht',value,np.asarray(bank['projection']))
    total=values('offset')+(weight[:,:,None]*(response-values('competing'))).sum(1)
    up,gate=(total*values('scale')[:,None]).T
    z=up*gate/(1+np.exp(-gate))
    assert np.isfinite(z).all()
    return z

def choices(bank,old,digit):
    return {m:predict(bank,old,digit,m)for m in ('full','flat','key','value')}

def interventions(bank,old,digit,proposed,reference):
    out={}
    for label,state in proposed.items():
        modes=choices(bank,state,digit) if label=='four'else dict(full=predict(bank,state,digit))
        for mode,candidate in modes.items():
            key=label if mode=='full'else mode
            out[key]=candidate
            if key not in ('flat',):
                out['change_'+key]=reference+candidate-predict(bank,old,digit,mode)
    return out
