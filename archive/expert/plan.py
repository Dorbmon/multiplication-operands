"""Arithmetic contrasts and development subspaces for one Qwen4 expert."""
import base64,json,gzip,sys
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'recent'))
from panel import DEV,EXCLUDE,sample,extra_rectangles
from matched import panel,facts
from scoring import load
from checkpoints import PREFIX

EXPERT=135
SITE=32
FRESH='13*6=78\n25*7=175\n82*4=328\n'
PROMPTS={'original':PREFIX,'fresh':FRESH}
SEEDS=(1103,473,6827,1099,9204)
SIZES=(1,4,16,64)
TOTAL=512
NAMES=('leading','tens','carry','multiplier','pc','ordinal','product')
def grid():
    return [(n,b)for n in range(10,100)for b in range(1,10)if n*b>=100 and (n,b)not in EXCLUDE]

def new_pairs():
    seen={(n,min(b,d),max(b,d))for n,b,d in sample('test')}
    seen.update((n,min(b,d),max(b,d))for n,b,d,*_ in load('q4_experts_opposed')['cases'])
    rows=[(n,b,d) for n,b in grid()if n//10 not in DEV
           for d in range(b+1,10)if n*b//100!=n*d//100 and (n,d)not in EXCLUDE
           and (n,b,d)not in seen]
    assert len(rows)==659
    return rows

def pairs():
    lookup={r:i for i,r in enumerate(grid())}
    return np.asarray([(lookup[n,a],lookup[n,c])for n,b,d in new_pairs()for a,c in [(b,d),(d,b)]])

def blocks():
    lookup={r:i for i,r in enumerate(grid())}
    def ix(rect):return [lookup[f]for f in facts(rect)]
    rect=np.asarray([ix(row)for row in extra_rectangles()])
    cross=np.asarray([[ix(row[i])for i in order] for row in panel() for order in [(0,1,2),(1,0,3)]])
    assert rect.shape==(918,4)and cross.shape==(862,3,4)
    return rect,cross

def pack(x):
    z=np.ascontiguousarray(x,dtype='<f4')
    assert np.isfinite(z).all()
    return base64.b64encode(z.tobytes()).decode()
def unpack(raw,cols=TOTAL):
    x=np.frombuffer(base64.b64decode(raw,validate=True),dtype='<f4').reshape(-1,cols).astype(float)
    assert len(x)==len(grid())and np.isfinite(x).all()
    return x
def table(name):
    return json.load(gzip.open(DATA/(name+'.json.gz')))

def development(z):
    n,b=np.asarray(grid()).T
    mask=np.isin(n//10,list(DEV))
    x=z[mask].astype(float)
    assert x.shape==(215,TOTAL)
    n,b=n[mask],b[mask]
    p=n*b
    h=p//100
    tens=p//10%10
    carry=n%10*b//10
    def means(y):return np.stack([x[y==k].mean(0)for k in sorted(set(y))])
    def basis(v):
        _,s,q=np.linalg.svd(v-v.mean(0),full_matrices=False)
        return q[:min(7,int((s>s[0]*1e-9).sum()))].T
    def trend(y):
        v=(y-y.mean())@x
        return (v/np.linalg.norm(v))[:,None]
    centers=means(h)
    assert len(centers)==8
    axes=dict(leading=basis(centers),tens=basis(means(tens)),carry=basis(means(carry)),
              multiplier=basis(means(b)),pc=basis(x),ordinal=trend(h),product=trend(p))
    assert list(axes)==list(NAMES) and axes['leading'].shape[1]==7
    for j,s in enumerate(SEEDS):
        rng=np.random.default_rng(s)
        axes['perm'+str(j)]=basis(means(rng.permutation(h)))
        axes['rand'+str(j)]=np.linalg.qr(rng.normal(size=(TOTAL,7)))[0]
    for a in axes.values():assert np.allclose(a.T@a,np.eye(a.shape[1]),atol=1e-8)
    rank=np.argsort(-centers.std(0),kind='stable')
    return dict(rank=rank.tolist(),support=np.bincount(h)[1:].tolist(),mean=x.mean(0),centers=centers,axes=axes)

def matched(x,target):
    return x*(np.linalg.norm(target,axis=1,keepdims=True)/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-18))

def variants(z,g,u,fit,index):
    i,j=index.T
    p=np.prod(grid(),axis=1)
    h=p//100-1
    a=z[i]
    x=z[j]-a
    assert np.min(np.linalg.norm(x,axis=1))>0
    out=dict(same=a,full=z[j],target_mean=fit['centers'][h[j]],own_mean=fit['centers'][h[i]],
             mean=np.broadcast_to(fit['mean'],a.shape),gate=g[j]*u[i],up=g[i]*u[j])
    for k,b in fit['axes'].items():
        y=(x@b)@b.T
        assert np.allclose(((x-y)*y).sum(1),0,atol=1e-7)
        out[k]=a+y
        out[k+'_size']=a+matched(y,x)
        if k=='leading':
            out['remove']=a+x-y
            out['remove_size']=a+matched(x-y,x)
    for size in SIZES:
        zero=np.zeros_like(x)
        cols=fit['rank'][:size]
        zero[:,cols]=x[:,cols]
        out['keep'+str(size)]=a+zero
        out['omit'+str(size)]=z[j]-zero
    return out

def rounded(y):
    """Float32 to nearest bfloat16 with ties to even, without an inference library."""
    bits=np.ascontiguousarray(y,dtype='<f4').view('<u4')
    assert np.isfinite(bits.view('<f4')).all()
    v=(bits+(0x7fff+((bits>>16)&1)))&0xffff0000
    return v.view('<f4').astype(float)

def summary(proposals):
    a=proposals['same']
    out={}
    for k,x in proposals.items():
        d=rounded(x)-a
        out[k]=dict(changed=int(np.sum((d!=0).any(1))),norm=float(np.linalg.norm(d,axis=1).mean()),
                    rms=float(np.mean(d*d)**.5),absolute=float(np.abs(d).sum()))
    return out
