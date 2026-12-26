"""Joint selection. The reported masks are binary and fixed across queries."""
import numpy as np
from sparsity import WIDTH,BLOCKS,matrix,score,rows

BUDGETS=(512,1024,2048,4096,8192,16384)
SEEDS=(4701,4702)
STEPS=400
BATCH=64
RATE=.015
def name(k,seed):return f'fit_{k}_{seed}'
def unpack(data,k):
    m=np.zeros(len(BLOCKS)*WIDTH,dtype=bool)
    ids=np.array(data['indices'])
    assert ids.shape==(k,)and ids.min()>=0 and ids.max()<len(m)
    assert np.all(np.diff(ids)>0)
    m[ids]=True
    return m.reshape(len(BLOCKS),WIDTH)

def masks(fit,initial):
    out={}
    for k in BUDGETS:
        for s in SEEDS:
            key=name(k,s)
            out[key]=unpack(fit[key],k)
        out['baseline'+str(k)]=matrix(initial,k//len(BLOCKS),True)
    return out

def choose(d):
    ok,hit,_=score(d,rows('dev'))
    ref=ok&hit['full']
    threshold=int(np.ceil(.9*ref.sum()))
    choices=[]
    for k in BUDGETS:
        values=[int((ref&hit[name(k,seed)]).sum())for seed in SEEDS]
        choices.append(dict(k=k,kept=values,passes=min(values)>=threshold))
    sufficient=[t['k']for t in choices if t['passes']]
    return dict(threshold=threshold,choices=choices,chosen=min(sufficient)if sufficient else max(BUDGETS),met=bool(sufficient))

def tests(bank,size):
    a,b=[bank[name(size,s)]for s in SEEDS]
    q=dict(bank,union=a|b,shared=a&b,only0=a&~b,only1=b&~a)
    for j,x in enumerate((a,b)):
        q['complement'+str(j)]=~x
        for layer in (16,17,18,19,20,21,22,23):
            h=x.copy()
            h[layer-16]=False
            q['omit'+str(j)+'_'+str(layer)]=h
        for layer,neuron in [(22,3533),(21,97),(20,3912)]:
            h=x.copy()
            h[layer-16,neuron]=False
            q['cell'+str(j)+'_'+str(layer)]=h
    for i in range(1,len(a)):
        q['front'+str(i)]=np.concatenate([a[:i],b[i:]])
        q['back'+str(i)]=np.concatenate([b[:i],a[i:]])
    return q
