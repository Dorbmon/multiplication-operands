"""Hold out both orientations, then use every other pair as a source."""
from itertools import combinations_with_replacement
import numpy as np
from factorizations_plan import DIGITS,IJ,ADD,A,B,build,interpolate

PAIRS=list(combinations_with_replacement(DIGITS,2))
SITES=["M20","S20"]
METHODS=["Single","Fit","Actual","Raw","Self"]

def plan():
    where,groups,labels,_,coef,_=build()
    source=np.array([[j for j in PAIRS if j!=tuple(labels[g])] for g in groups])
    i=np.array(IJ)[where]
    eq=source.prod(2)==i.prod(1)[:,None]
    assert source.shape==(32,44,2) and (eq.sum(1)==1).all()
    same=eq.argmax(1)
    ids=(10*where[:,None]+np.arange(10)).ravel()
    return ids,groups,labels,where,source,same,coef[:4]

def means(x):
    """Mean over every units value except the one being predicted."""
    return (x.sum(axis=1,keepdims=True)-x)/9

def shifts(x,d):
    ids,groups,labels,where,source,same,coef=d
    x=x.astype("f8",copy=False).reshape(81,10,-1)
    n=x.shape[2]
    truth,base,_,fit=interpolate(x,coef).reshape(4,len(where),10,n)
    assert np.array_equal(truth,x[where])
    v=np.empty((44,len(where),10,n))
    z=np.empty_like(v)
    own=np.empty_like(truth)
    for g,(a,b) in enumerate(labels):
        rows=np.flatnonzero(groups==g)
        keep=np.ones(81,bool)
        keep[where[rows]]=False
        assert np.array_equal(~keep,((A==a)&(B==b))|((A==b)&(B==a)))
        mat=ADD@np.linalg.pinv(ADD[keep],rcond=1.e-11)
        add=(mat@x[keep].reshape(-1,10*n)).reshape(81,10,n)
        assert np.allclose(base[rows],add[where[rows]],rtol=0,atol=1.e-10)
        own[rows]=means(truth[rows].mean(axis=0,keepdims=True))
        c,e=source[rows[0]].T
        l,r=(c-1)*9+e-1,(e-1)*9+c-1
        assert keep[l].all() and keep[r].all()
        u=means((x[l]+x[r])/2)
        v[:,rows]=u[:,None]
        z[:,rows]=(u-means((add[l]+add[r])/2))[:,None]
    w=np.arange(len(where))
    vw=v[same,w]
    zw=z[same,w]
    for j,name in enumerate(METHODS):
        values=np.empty((45,len(where),10,n),dtype="f4")
        values[0]=truth
        if name=="Single":values[1:]=base+z
        if name=="Fit":values[1:]=fit+(z-zw)
        if name=="Actual":values[1:]=truth+(z-zw)
        if name=="Raw":values[1:]=truth+(v-vw)
        if name=="Self":values[1:]=truth+(v-own)
        if 1<=j<=3:
            ref=fit if j==1 else truth
            assert np.array_equal(values[1+same,w],ref.astype("f4"))
        yield name,values.reshape(45,len(ids),n)
