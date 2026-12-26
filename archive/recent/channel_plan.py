"""A fixed factorial calibration and paired interventions in individual MLP channels."""
from pathlib import Path
import hashlib
import itertools
import sys

import numpy as np

from checkpoints import PREFIX
from panel import ALT_PREFIX
sys.path.append(str(Path(__file__).resolve().parents[1]/'factor_split'))
from split_plan import cases,targets

SITES={'q25':16,'q35s':15}
PROMPTS={'original':PREFIX,'new':ALT_PREFIX}
TENS=(2,5,8)
UNITS=(0,1,2,4,5,6,7,8,9)
HISTORIES=(14,37,56,71)
SEEDS=(1448,8047,391)
FIELDS=('mix_a','mix_u','main_a','main_u')


def panel():
    return [[10*a+u,b,h] for a,u,b,h in itertools.product(TENS,UNITS,range(1,10),HISTORIES)]


def grid():
    rows=cases('test')
    assert len(rows)==672 and all(n//10 not in TENS for n,b,d in rows)
    assert sorted([n,d,b] for n,b,d in rows)==rows
    for row in rows:
        vals=targets(*row)
        assert 100<=min(vals)<=max(vals)<1000 and len({v//10%10 for v in vals})==6
    return rows


def effects(z):
    # axes left tens, left units, multiplier, history, query, channel
    assert z.shape[:2]==(len(panel()),3)
    y=z.reshape(len(TENS),len(UNITS),9,len(HISTORIES),3,-1).astype(np.float64)
    avg=y.mean(2,keepdims=True)
    def variation(d):
        a=d.mean(1).var(0,ddof=1).mean((0,1))
        u=d.mean(0).var(0,ddof=1).mean((0,1))
        return a,u
    return np.stack((*variation(y-avg),*variation(avg))).astype(np.float32)


def masks(measured):
    # Four statistics for each layer, three answer queries and C channels.
    assert measured.ndim==4 and measured.shape[1:3]==(4,3)
    assert (measured>=0).all() and np.isfinite(measured).all()
    a,u,s,t=measured.transpose(1,0,2,3)
    high=(a>u).astype(np.float32)
    share=high.mean(-1,keepdims=True)
    d={'role':high,'fixed':high[:,:1],'digit':(s>t).astype(np.float32),
       'soft':share,'major':(share>.5).astype(np.float32),
       'block':(high.mean((1,2),keepdims=True)>.5).astype(np.float32)}
    for j,seed in enumerate(SEEDS):
        rng=np.random.default_rng(seed)
        changed=np.stack([item[:,rng.permutation(item.shape[1])] for item in high])
        assert np.array_equal(changed.sum(-1),high.sum(-1))
        assert np.array_equal((changed[:,:1]==changed).sum(-1),(high[:,:1]==high).sum(-1))
        d['random'+str(j+1)]=changed
    return {k:np.broadcast_to(v,high.shape) for k,v in d.items()}


def digest(a):
    return hashlib.sha256(a.astype('<f4',copy=False).tobytes()).hexdigest()


def settings():
    # Method, whether to take the complement, shared input, source for changed value
    out={'original':['all',True,0.,'mean'],'full':['all',False,1.,'mean'],
         'actual':['all',False,1.,'actual'],'middle_b':['all',True,.5,'mean'],
         'middle_d':['all',False,.5,'mean']}
    for k in ('role','fixed','digit','soft','major','block','random1','random2','random3',
              'leftskip','rightskip','donor','q1','q3','q5','q7'):
        for side in ('high','low'):
            name='role' if k in ('leftskip','rightskip','donor') else k
            rho={'leftskip':0.,'rightskip':1.}.get(k,.5)
            out[k+'_'+side]=[name,side=='low',rho,'actual' if k=='donor' else 'mean']
    return out


def weights(measured):
    m=masks(measured)
    w=np.ones_like(m['role'])
    m['all']=w
    for mask in (1,3,5,7):
        m['q'+str(mask)]=w*np.array([bool(mask&1<<j) for j in range(3)])[None,:,None]
    out={}
    for key,(base,reverse,share,source) in settings().items():
        channels=1-m[base] if reverse else m[base]
        shared=channels[0,:,0] if base.startswith('q') else np.full(3,share,dtype=np.float32)
        out[key]=(channels,shared,source)
    return out
