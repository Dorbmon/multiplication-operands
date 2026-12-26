"""Calculate scores from separate tables. All multiplications involving both inputs are explicit."""
from pathlib import Path
import sys
import numpy as np
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'isolated'))
from design import grid,name,load,SITES,BACKGROUNDS,PROMPTS
from panel import DEV
SIZES=(1,2,4,8,16,32,64,128,256,512,1024)
SEEDS=(8413,621,188,1902,33013)
DATA=ROOT/'data'
TRAIN=np.array([n//10 in DEV for n in range(10,100)])
assert TRAIN.sum()==30
def read(label):
    with np.load(DATA/(label+'.npz'),allow_pickle=False)as store:
        result={}
        for k,v in store.items():
            if k.endswith('_shape'):continue
            if v.dtype==np.uint8:
                assert len(v)==4
                v=v.T.copy().view(np.float32).reshape(store[k+'_shape'])
                assert np.isfinite(v).all()
            result[k]=v
    return result
def product(left,right,weight):
    # Matrix multiplication order avoids forming a 90 by 9 by width tensor.
    k=left.shape[1]
    return (left@(right[:,None,:]*weight[None]).reshape(-1,k).T).reshape(len(left),len(right),-1)
class Rule:
    def __init__(self,label):
        s=self.raw=read(label)
        self.blocks=list(range(int(s['read']),int(s['merge'])+1))
        self.width=s['w'+str(self.blocks[0])].shape[1]
        self.size=len(self.blocks)*self.width
        def stack(k):return np.hstack([s[k+str(i)]for i in self.blocks]).astype(float)
        w=self.w=stack('w')
        g=stack('g')
        u=stack('u')
        self.rawpairs=[(g[:90],u[90:]),(u[:90],g[90:])]
        l=s['linear'].astype(float)
        x=self.x=l[1:91].copy()
        y=self.y=l[91:].copy()
        a=self.bias=s['bias'].astype(float)
        self.rawadd=x[:,None]+y[None]+a
        pairs=self.pairs=[]
        for left,right in self.rawpairs:
            m=left[TRAIN].mean(0)
            n=right.mean(0)
            left=left-m
            right=right-n
            # The additive part now contains both one-input terms and
            # the constant contribution of the product of the means.
            x+=(left*n)@w.T
            y+=(right*m)@w.T
            a+=(m*n)@w.T
            pairs.append((left,right))
        self.add=x[:,None]+y[None]+a
    def score(self,ids=None,raw=False,direction=None):
        v=0.
        idx=slice(None) if ids is None else ids
        for i,(l,r)in enumerate(self.rawpairs if raw else self.pairs):
            if direction is not None and direction!=i:continue
            v=v+product(l[:,idx],r[:,idx],self.w[:,idx])
        return v
    def selection(self):
        def inner(a,b):return (a*b).mean(0)
        x,y=self.pairs[0]
        u,v=self.pairs[1]
        x=x[TRAIN]
        u=u[TRAIN]
        energy=inner(x,x)*inner(y,y)+inner(u,u)*inner(v,v)+2*inner(x,u)*inner(y,v)
        weight=inner(self.w,self.w)
        assert np.all(energy>=-1.e-8)
        return np.argsort(-energy*weight,kind='stable')
    def block(self,idx):
        return self.blocks[idx//self.width],int(idx%self.width)
    def dump(self,order,count):
        # The only joint dependence at evaluation is channel-wise multiplication.
        terms=[]
        for i in order[:count]:
            l,b=self.block(i)
            left=np.stack([x[:,i]for x,y in self.pairs],1)
            right=np.stack([y[:,i]for x,y in self.pairs[::-1]],1)
            terms.append(dict(block=l,channel=b,left=left.tolist(),right=right.tolist(),
                              coefficients=self.w[:,i].tolist()))
        return dict(bias=self.bias.tolist(),left=self.x.tolist(),right=self.y.tolist(),terms=terms)
