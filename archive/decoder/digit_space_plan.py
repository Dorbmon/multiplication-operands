"""One set of eight-dimensional subspaces for both prompt layouts."""
from collections import OrderedDict
import numpy as np
from settings import development
from factorizations_plan import categories

BASES=[f"First{i}" for i in range(1,9)]+["High","Tens","Interaction","Raw"]+[f"Shuffle{j}" for j in range(1,6)]
MODES=["Ordinary","Edited"]
SCALES=[1.,.5,2.,-1.]
VARIANTS=["Part","Rest","Length","Other"]
METHODS=["Original","Changed"]+[k+" "+v for k in BASES for v in VARIANTS]

def first(y):return np.where(y>=100,y//100,y//10)

def train(x):
    n,b=np.array(development()).T
    assert x.shape==(len(n),896) and x.dtype==np.float32 and len(n)==261
    x=x.astype("f8")
    y=n*b
    h=first(y)
    a=np.column_stack((categories(n),categories(10*(n%10)+b)))
    def residual(v):
        return v-a@np.linalg.lstsq(a,v,rcond=1.e-10)[0]
    target=residual(x)
    assert np.max(abs(a.T@target))<1.e-10
    def regress(label):
        z=residual(categories(label))
        weights=np.linalg.lstsq(z,target,rcond=1.e-10)[0]
        return z@weights,weights
    def top(mat):
        u,s,v=np.linalg.svd(mat,full_matrices=False)
        assert s[7]>1.e-7
        return v[:8].T
    digit,w=regress(h)
    assert w.shape==(9,896) and np.linalg.matrix_rank(digit,tol=1.e-8)==8
    assert np.linalg.norm(w.sum(0))<1.e-10
    g=top(digit)
    assert np.max(abs(w@g@g.T-w))<1.e-9
    out=OrderedDict((f"First{i}",g[:,:i]) for i in range(1,9))
    out["High"]=top(regress(n//10*b)[0])
    out["Tens"]=top(regress(y//10%10)[0])
    out["Interaction"]=top(target)
    out["Raw"]=top(x-x.mean(0,keepdims=True))
    for j in range(1,6):
        out[f"Shuffle{j}"]=top(regress(np.random.default_rng(700+j).permutation(h))[0])
    assert list(out)==BASES
    for q in out.values():assert np.allclose(q.T@q,np.eye(q.shape[1]),rtol=0,atol=1.e-10)
    return out,w

if __name__=="__main__":train(np.random.default_rng(12).normal(size=(261,896)).astype("f4"))
