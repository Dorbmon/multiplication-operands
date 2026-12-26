"""Linear reconstruction of a withheld pair using *other* factorizations."""
from functools import lru_cache
from itertools import combinations_with_replacement
import numpy as np

DIGITS=range(1,10)
IJ=[(a,b) for a in DIGITS for b in DIGITS]
A,B=np.array(IJ).T
QUESTIONS=[[10*a+u,b] for a,b in IJ for u in range(10)]
STAGES=[f"{p}{b}" for b in range(24) for p in ("M","S")]
ACTIVE=STAGES[32:]
RANDOM=32
NAMES=["ordinary","add","product","other9","sum","powers"]+[f"scramble{j}" for j in range(RANDOM)]
SEED=82119

def categories(v):
    return (v[:,None]==np.unique(v)).astype("f8")

ADD=np.column_stack([categories(A),categories(B)])
PRODUCT=np.column_stack([ADD,categories(A*B)])
SUM=np.column_stack([ADD,categories(A+B)])
POWER=np.column_stack([ADD,*[((A-5)/4)**i*((B-5)/4)**j
                              for i in range(1,5) for j in range(1,5)]])

def forecast(x,targets):
    train=np.ones(len(x),bool)
    train[targets]=False
    if np.linalg.matrix_rank(x[train],tol=1.e-9)!=np.linalg.matrix_rank(x,tol=1.e-9):
        return None
    w=np.zeros((len(targets),len(x)))
    w[:,train]=x[targets]@np.linalg.pinv(x[train],rcond=1.e-11)
    assert np.allclose(w@x,x[targets],rtol=0,atol=1.e-9)
    return w

def build():
    index=[]
    labels=[]
    groups=[]
    legal=[]
    coef=[]
    permutations=[]
    rng=np.random.default_rng(SEED)
    for a,b in combinations_with_replacement(DIGITS,2):
        target=np.flatnonzero(((A==a)&(B==b))|((A==b)&(B==a)))
        w=forecast(PRODUCT,target)
        if w is None:continue
        z=forecast(ADD,target)
        p=forecast(POWER,target)
        s=forecast(SUM,target)
        assert z is not None and p is not None
        # Some sum hypotheses may be underidentified. Mark the absent
        # predictions and use additive placeholders only for batch alignment.
        legal.extend([s is not None]*len(target))
        if s is None:s=z
        other=np.flatnonzero(A*B==a*b)
        other=other[~np.isin(other,target)]
        assert len(other)
        free=[x for x in DIGITS if x not in (a,b)]
        order=[]
        shuffle=[]
        for _ in range(10000):
            perm=np.arange(10)
            perm[free]=rng.permutation(free)
            if np.any(perm[A[other]]*perm[B[other]]==a*b):continue
            if perm.tolist() in order:continue
            order.append(perm.tolist())
            # Assign each actual training cell a scrambled design row.
            where=(perm[A]-1)*9+perm[B]-1
            assert np.array_equal(where[target],target)
            shift=w[:,where]
            assert np.allclose(shift@PRODUCT[where],PRODUCT[target])
            assert np.allclose(shift@ADD,ADD[target])
            assert np.allclose(shift@shift.T,w@w.T)
            if not shuffle:
                assert np.allclose(shift,forecast(PRODUCT[where],target))
            shuffle.append(shift)
            if len(shuffle)==RANDOM:break
        assert len(shuffle)==RANDOM
        index.extend(target)
        groups.extend([len(labels)]*len(target))
        labels.append([a,b])
        permutations.append(order)
        coef.append(np.stack([np.eye(81)[target],z,w,w,s,p,*shuffle]))
    assert len(set(index))==len(index)==32 and len(labels)==18
    where=np.array(index)
    coef=np.concatenate(coef,axis=1)
    assert coef.shape==(len(NAMES),32,81)
    bad=where[:,None]//9+(where[:,None]%9)*9
    assert np.max(np.abs(coef[1:,np.arange(32),where]))==0
    assert np.max(np.abs(coef[1:,np.arange(32),bad.ravel()]))==0
    return where,np.array(groups),labels,np.array(legal),coef,permutations

def verify(result):
    """Compare the reduced and full designs using exact exclusions."""
    where,groups,labels,legal,coef,perms=result
    b=categories(A*B).reshape(9,9,-1)
    center=b-b.mean(0,keepdims=True)-b.mean(1,keepdims=True)+b.mean((0,1),keepdims=True)
    rank=np.linalg.matrix_rank(center.reshape(81,-1),tol=1.e-9)
    assert rank==31 and np.linalg.matrix_rank(PRODUCT)==48
    # Synthetic data under the null and under the stated hypothesis.
    rng=np.random.default_rng(43111)
    additive=ADD@rng.normal(size=(18,10*4))
    synthetic=additive.reshape(81,10,4)+categories(A*B)[:,None,:]@rng.normal(size=(36,4))
    predicted=interpolate(synthetic,coef)
    differences=np.linalg.norm(predicted-predicted[:1],axis=(1,2))
    assert differences[2:4].max()<1.e-8 and differences[6:].min()>1.
    for f in (ADD,SUM,POWER,PRODUCT):
        assert np.isfinite(f).all()
    full=np.column_stack([np.kron(ADD,np.eye(10)),np.repeat(categories(A*B),10,axis=0)])
    # Applying the formula to an identity matrix exposes every coefficient.
    allweights=interpolate(np.eye(810,dtype="f8").reshape(81,10,810),coef[:4])
    assert np.allclose(allweights[2]@full,allweights[0]@full)
    for g in range(len(labels)):
        rows=np.flatnonzero(groups==g)
        indices=(rows[:,None]*10+np.arange(10)).ravel()
        removed=(where[rows,None]*10+np.arange(10)).ravel()
        assert np.max(np.abs(allweights[1:,indices][:,:,removed]))==0
        direct=forecast(full,removed)
        assert direct is not None and np.max(np.abs(direct-allweights[2,indices]))<1.e-9
    return dict(rank=int(rank),full=int(np.linalg.matrix_rank(full)),witnesses=int(legal.sum()),
                synthetic=[float(n) if n>1.e-8 else 0. for n in differences])

def interpolate(x,coef):
    """x groups 81 ordered pairs by 10 values of the units digit."""
    n=x.shape[-1]
    x=x.astype("f8",copy=False)
    mean=x.mean(1)
    add=coef[1]
    dev=x-mean[:,None]
    units=(add@dev.reshape(81,-1)).reshape(len(add),10,n)
    y=(coef@mean)[:,:,None]+units[None]
    y[0]=(coef[0]@x.reshape(81,-1)).reshape(len(add),10,n)
    y[3]-=((coef[2]-add)@dev.reshape(81,-1)).reshape(len(add),10,n)/9
    return y.reshape(len(coef),-1,n)

if __name__=="__main__":
    d=build()
    print(d[2],d[3].sum(),flush=True)
    print(verify(d))
