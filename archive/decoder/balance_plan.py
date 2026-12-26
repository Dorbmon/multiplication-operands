"""Split a prediction into contrasts within answer groups and their complement."""
import numpy as np
from factorizations_plan import QUESTIONS,STAGES,build,interpolate,categories

LABELS=["Answer","First","Tens","Sum"]
SITES=["M20","S20"]
PARTS=["Within","Across"]
RULES=["Add","Subtract","Match","Reverse","Remove"]
NAMES=["Ordinary","Add","Product"]+[f"{k} {p} {r}" for k in LABELS for p in PARTS for r in RULES]

def design(n,b):
    y=n*b
    x=np.column_stack((categories(n),categories(10*(n%10)+b)))
    first=np.array([int(str(i)[0]) for i in y])
    return x,[categories(t) for t in (y,first,y//10,n//10+b)]

def split(w,x,y):
    # Orthogonalize additive effects with respect to the label indicators.
    # Regress the weights on the residualized columns.
    def center(v):return v-y@((y.T@v)/y.sum(0)[:,None])
    r=center(w[:,None])
    a=center(x)
    residual=(r-a@np.linalg.lstsq(a,r,rcond=1.e-10)[0])[:,0]
    return np.stack((residual,w-residual))

def plan(check=False):
    where,groups,labels,_,coef,_=build()
    ids=(where[:,None]*10+np.arange(10)).ravel()
    n,b=np.array(QUESTIONS).T
    weights=np.zeros((4,2,len(labels),810))
    for g,(a,h) in enumerate(labels):
        rows=np.flatnonzero(groups==g)
        train=np.ones(810,bool)
        train[ids.reshape(-1,10)[rows]]=False
        x,z=design(n[train],b[train])
        d=(coef[2,rows]-coef[1,rows]).repeat(10,axis=1)/10
        assert not d[:,~train].any() and np.allclose(d,d[:1],rtol=0,atol=1.e-12)
        w=d[0,train]
        for key,y in enumerate(z):
            r,h=split(w,x,y)
            assert max(abs(r@y))<1.e-11
            assert max(abs(r@x))<1.e-11 and max(abs(h@x))<1.e-11
            assert abs(r@h)<1.e-12 and min(r@r,h@h)>1.e-12
            if check:
                mat=np.column_stack((x,y))
                ref=mat@np.linalg.lstsq(mat,w,rcond=1.e-10)[0]
                assert np.allclose(h,ref,rtol=0,atol=1.e-10)
                assert np.max(np.abs(r@mat))<1.e-10
            weights[key,:,g,train]=np.stack((r,h),axis=1)
    assert np.allclose(weights.sum(1)[:,groups],(coef[2]-coef[1]).repeat(10,axis=1)/10,rtol=0,atol=1.e-12)
    return ids,groups,labels,coef[:4],weights

def steps(x,d,active):
    ids,groups,labels,coef,weights=d
    x=x.astype("f8",copy=False).reshape(810,-1)
    truth,base,fit,_=interpolate(x.reshape(81,10,-1),coef)
    assert np.array_equal(truth,x[ids])
    diff=weights@x
    total=diff.sum(1)
    lengths=np.linalg.norm(diff,axis=-1)
    idx=np.repeat(groups,10)
    assert np.allclose(total[:,idx],fit-base,rtol=0,atol=1.e-10)
    assert np.min(lengths)>0
    norms=np.linalg.norm(total,axis=-1)
    errors=[np.linalg.norm(x-y,axis=-1)**2 for x,y in ((truth,base),(truth,fit))]
    values=[truth,base,fit]
    for i in range(len(LABELS)):
        for j in range(2):
            part=diff[i,j,idx]
            errors.append(((truth-base-part)**2).sum(1))
            if active:
                matched=part*(norms[i,idx]/lengths[i,j,idx])[:,None]
                values.extend([base+part,base-part,base+matched,base-matched,truth-part])
    return (np.stack(values).astype("f4") if active else None,
            np.array(errors).reshape(len(errors),32,10).sum(-1),lengths,norms[0])

if __name__=="__main__":
    d=plan(True)
    trial=steps(np.random.default_rng(7683).normal(size=(810,7)),d,True)
    print([x.shape for x in trial])
    print(((d[-1]**2).sum(-1)/(d[-1]**2).sum((-1,1))[:,None])[:,0].mean(-1))
