"""Arithmetic hypotheses and linear maps. No torch import is needed for scoring."""
import numpy as np
from pathlib import Path
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
STEPS=[-1,1,-.5,.5]
PERIOD=(1000,100,10)
def grid():
    return [[n,b]for n in range(10,100) for b in range(1,10) if n*b>=100 and (n,b)!=(67,5)]

def development(rows):
    return np.array([n//10 in (2,5,8) for n,b in rows])
def product(rows):
    return np.prod(rows,axis=1)
def digits(p):
    return np.array([p//100,p//10%10,p%10]).T

def hypotheses():
    return ['phase1','phase2','bins1','bins2','read2']+['shuffle'+str(k)for k in (17,29,53,71,103)]
def permutation(name):
    if name.startswith('shuffle'):
        return np.random.default_rng(int(name[7:])).permutation(10)
    return np.arange(10)

def design(y,k):
    phase=np.asarray(y)[:,None]*np.arange(1,k+1)*2*np.pi
    return np.concatenate([np.ones_like(phase[:,:1]),np.cos(phase),np.sin(phase)],1)

def change(k,offset):
    angle=offset*np.arange(1,k+1)*2*np.pi/10
    C,S=np.diag(np.cos(angle)),np.diag(np.sin(angle))
    return np.block([[C,S],[-S,C]])

def fit(train,write,readout,p,pos,name):
    """Return development mean, basis and continuous or categorical predictions."""
    k=1 if name.endswith('1')and not name.startswith('shuffle')else 2
    phase=p/PERIOD[pos]
    h=np.floor(phase*10+1e-8).astype(int)%10
    assert np.array_equal(h,digits(p)[:,pos])
    center=.5 if pos<2 else 0
    if not name.startswith('phase'):
        phase=(permutation(name)[h]+center)/10
    A=design(phase,k)
    if name=='read2':
        B=np.linalg.lstsq(design((np.arange(10)+center)/10,k),readout,rcond=1e-10)[0]
        # Only directions are used. Center the actual write, not the unembedding.
        B[0]=write[train].mean(0)
    else:B=np.linalg.lstsq(A[train],write[train],rcond=1e-10)[0]
    Q=B[1:]
    inv=np.linalg.pinv(Q,rcond=1e-9)
    assert np.allclose(Q@inv,np.eye(2*k),atol=1e-6)
    T={}
    for z in STEPS+[0]:
        r=change(k,z)
        assert np.allclose(r.T@r,np.eye(2*k),atol=1e-10)
        T[z]=(inv,(r-np.eye(2*k))@Q)
    return B[0],A@B,T

def arms():
    return [['clean',0],['phase2',0]]+[[n,z] for n in hypotheses()for z in STEPS]
