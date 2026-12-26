"""Shared panel, mask, accuracy and selection rules. No inference imports."""
import numpy as np
import json
import gzip
import base64
import hashlib
from pathlib import Path

ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
DEV=(2,5,8)
DEMO={(23,4),(67,5)}
PROMPTS=('23*4=92\n67*5=335\n','58*9=522\n26*3=78\n')
TAGS=('original','alternate')
WIDTH=4864
BLOCKS=tuple(range(16,24))
SIZES=tuple(2**j for j in range(3,13))+(WIDTH,)
SEEDS=(4521,169,5944,3769,21744)

def load(name):
    return json.load(gzip.open(DATA/(name+'.json.gz')))

def rows(split):
    a=[(n,b,d)for n in range(10,100) if (n//10 in DEV)==(split=='dev')
          for b in range(1,10) for d in range(1,10)
          if b!=d and (n,b)not in DEMO and (n,d)not in DEMO]
    if split=='dev':return [r for r in a if r[0]*min(r[1:])>=100]
    # Preserve the earlier batch shapes on the three-digit comparisons.
    return sorted(a,key=lambda q:0 if min(q[1:])*q[0]>=100 else 1)

def batches(split,size):
    r=rows(split)
    for start,end in ([(0,len(r))] if split=='dev'else [(0,2510),(2510,len(r))]):
        for j in range(start,end,size):
            yield j,r[j:min(end,j+size)]

def digest():
    base=ROOT.parent
    h=hashlib.sha256()
    for f in ('sparse/sparsity','sparse/rank','sparse/replay','links/bounded','circuit/engine',
              'circuit/grid','circuit/paths','circuit/circuit_test'):
        h.update((base/(f+'.py')).read_bytes())
    return h.hexdigest()

def encode(x):
    return base64.b64encode(np.ascontiguousarray(x,dtype='<f8').tobytes()).decode()

def decode(x):
    z=np.frombuffer(base64.b64decode(x,validate=True),dtype='<f8').reshape(len(BLOCKS),WIDTH)
    assert np.isfinite(z).all()
    return z

def statistics(parts):
    out={}
    for name in ('integral','norm'):
        sums=sum(decode(p[name])for p in parts)
        n=sum(len(p['first'])for p in parts)
        assert n==len(rows('dev'))
        out[name]=np.sqrt(sums/n)
    return out

def matrix(score,k,global_order):
    out=np.zeros_like(score,dtype=bool)
    if global_order:
        out.ravel()[np.argsort(-score.ravel(),kind='stable')[:len(BLOCKS)*k]]=True
    else:
        ind=np.argsort(-score,kind='stable',axis=1)
        np.put_along_axis(out,ind[:,:k],True,1)
    assert out.sum()==len(BLOCKS)*k
    return out

def candidates(score):
    return {name+str(k):matrix(score,k,glob)for k in SIZES for glob,name in [(False,'layer'),(True,'global')]}

def match(x,number):
    # Keep four predictions so both lengths are available. For a two-digit
    # product only the first three tokens through newline enter the score.
    y=np.asarray(x)
    assert y.shape==(len(number),4)
    i,j=np.divmod(number,100)
    t,u=np.divmod(j,10)
    short=(y[:,0]==t+15)&(y[:,1]==u+15)&(y[:,2]==198)
    long=(y[:,0]==i+15)&(y[:,1]==t+15)&(y[:,2]==u+15)&(y[:,3]==198)
    return np.where(i==0,short,long)

def score(data,ps):
    n,b,d=np.asarray(ps).T
    hits={k:match(y,n*d)for k,y in data.items()}
    base={k:match(y,n*b)for k,y in data.items()}
    ok=base['clean']&hits['target']
    return ok,hits,base

def select(data):
    ok,hit,_=score(data,rows('dev'))
    eligible=hit['full']&ok
    threshold=int(np.ceil(.90*eligible.sum()))
    records=[]
    for k in SIZES:
        for glob in (False,True):
            name=('global'if glob else 'layer')+str(k)
            x=hit[name]&ok
            kept=int((x&eligible).sum())
            records.append(dict(k=k,global_order=glob,name=name,kept=kept,hit=int(x.sum())))
    result=min((q for q in records if q['kept']>=threshold),key=lambda q:(q['k'],-q['hit'],q['global_order']))
    return dict(n=int(ok.sum()),reference=int(eligible.sum()),threshold=threshold,records=records,winner=result)

def alternatives(stats,choice):
    masks=candidates(stats['integral'])
    selected=masks[choice['name']]
    out={'selected':selected,'complement':~selected}
    sizes=selected.sum(1)
    strength=np.argsort(-stats['norm'],axis=1,kind='stable')
    def fixed(order):
        m=np.zeros_like(selected)
        for i,k in enumerate(sizes):m[i,order[i,:k]]=True
        return m
    out['norm']=fixed(strength)
    for seed in SEEDS:
        rng=np.random.default_rng(seed)
        out['random'+str(seed)]=fixed(rng.permuted(strength,axis=1))
    for i,j in enumerate(BLOCKS):
        m=selected.copy()
        m[i]=False
        out['omit'+str(j)]=m
    for k in SIZES:
        if k<WIDTH:out['level'+str(k)]=masks[('global' if choice['global_order'] else 'layer')+str(k)]
    return out
