"""Three matched operators with an identical sequence of earlier tokens."""
import itertools
import numpy as np
PREFIX='23*4=92\n57+5=62\n81-8=73\n'
OPS='*+-'
PAIRS=((0,1),(0,2),(1,2))
NAMES=('query','operator','right','equals')

def grid(stage):
    if stage=='dev':
        return [[n,b]for n in range(10,100) if n//10 in (2,5,8) and n!=23 for b in range(1,10)]
    if stage=='test':
        return [[n,b]for n in range(10,100) if n//10 not in (2,5,8)for b in range(1,10)if(n,b)!=(67,5)]
    raise KeyError(stage)

def gains(values):
    """Mean over all orders for a binary, possibly interacting response."""
    assert values.shape[-1]==16
    f=np.zeros((*values.shape[:-1],4),dtype=np.float64)
    for order in itertools.permutations(range(4)):
        mask=0
        for k in order:
            new=mask|(1<<k)
            f[...,k]+=(values[...,new]-values[...,mask])/24
            mask=new
    assert np.allclose(f.sum(-1),values[...,-1]-values[...,0])
    return f

def directed():
    return [(0,1),(1,0),(0,2),(2,0)]

def scan():
    blocks=list(range(17))
    m=dict(null=[],all=blocks,keepR=blocks,keepE=blocks,M0=None,A0=None)
    m.update({'one'+str(i):[i]for i in blocks})
    m.update({'omit'+str(i):[j for j in blocks if j!=i]for i in blocks})
    m.update({'before'+str(i):blocks[:i]for i in blocks[1:]})
    return m

def performance(d):
    w=np.array(d,dtype=np.float64)
    m,n=w[:,:,0],w[:,:,1]
    denom=np.abs(m-n).sum((0,1))
    assert np.all(denom>0)
    err=(np.abs(w-n[:,:,None,:]).sum((0,1))/denom).T
    assert np.allclose(err[:,0],1.) and not err[:,1].any()
    return err

def selection(o,which=0):
    fields=['base','target']+list(o['plan'])
    e=performance(o['dev']['weights'])[which]
    return int(min(range(17),key=lambda j:e[fields.index('one'+str(j))]))

def relay(i):
    m=dict(null=['ref',0],all=['ref',1],keep=['force',0])
    for j in range(17):
        m[f'start{j}']=['start',j]
        m[f'persist{j}']=['persist',j]
        if j<16:
            for tag in ['attention','mlp','state']:
                m[tag+str(j)]=[tag,j]
    for h in range(14):
        m[f'oneH{h}']=['head',i,h]
        m[f'omH{h}']=['without',i,h]
    return m

def pivot(o):
    s=['base','target']+list(o['plan'])
    err=performance(o['dev']['weights'])
    before=err[:,[s.index('persist'+str(i))for i in range(17)]]
    j=np.argmax(np.diff(before,axis=1),axis=1)
    assert j[0]==j[1]
    return int(j[0])

def headrows():
    modes={'null':['none',[]],'all':['reference',[]],'prior':['both',[]]}
    for key in ['keys','values','both']:
        modes[key]=[key,list(range(14))]
        for h in range(14):
            modes[key+str(h)]=[key,[h]]
            if key=='both':modes['omit'+str(h)]=[key,[j for j in range(14)if j!=h]]
    return modes
