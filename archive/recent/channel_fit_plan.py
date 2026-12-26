"""Specify the masks and the exact held-out interventions without the model library."""
import base64
import hashlib

import numpy as np

from channel_plan import grid,cases,targets,SITES,PROMPTS,digest

SEEDS=(760,761,762)
STEPS=192
SOFT=144
BS=24
LR=.08
SHUFFLE=8701


def specs():
    for account in (0,1):
        for seed in SEEDS:
            for mode in ('binary','scalar'):
                yield account,seed,mode


def key_for(account,seed,mode):return f'{mode}_{account}_{seed}'


def training():
    rows=cases('dev')
    assert len(rows)==382 and not {n//10 for n,b,d in rows}&{n//10 for n,b,d in grid()}
    return rows


def recipes():
    trial={}
    for a,s,m in specs():
        for kind in (('binary','shuffled','average') if m=='binary' else ('scalar',)):
            root=key_for(a,s,kind)
            for h in ('high','low'):
                trial[root+'_'+h]=[a,s,m,kind,h]
    return trial


def unpack(v):
    raw=base64.b64decode(v['mask'],validate=True)
    shape=tuple(v['shape'])
    if v['mode']=='binary':
        z=np.unpackbits(np.frombuffer(raw,np.uint8))
        assert len(z)==np.prod(shape)
        z=z.reshape(shape).astype(np.float32)
    else:
        z=np.frombuffer(raw,'<f4').reshape(shape)
        assert np.isfinite(z).all() and (z>=0).all() and (z<=1).all()
    assert digest(z)==v['sha256']
    return z


def decode(dictionary,shape):
    full=np.ones(shape,np.float32)
    def arm(mask,scale=.5,source='mean'):
        return mask,np.full(3,scale,dtype=np.float32),source
    out={'original':arm(0*full,0.),'full':arm(full,1.),'actual':arm(full,1.,'actual')}
    accepted=set()
    for a,s,m in specs():
        name=key_for(a,s,m)
        record=dictionary[name]
        accepted.add(name)
        assert (record['account'],record['seed'],record['mode'])==(a,s,m)
        z=unpack(record)
        assert z.shape==(*shape[:2],shape[2] if m=='binary' else 1)
        plans={m:z}
        if m=='binary':
            rng=np.random.default_rng(SHUFFLE)
            perm=np.stack([x[:,rng.permutation(x.shape[1])] for x in z])
            assert np.array_equal(z.sum(-1),perm.sum(-1))
            plans.update(shuffled=perm,average=z.mean(-1,keepdims=True))
        for kind,y in plans.items():
            label=key_for(a,s,kind)
            out[label+'_high']=arm(np.broadcast_to(y,shape))
            out[label+'_low']=arm(np.broadcast_to(1-y,shape))
    assert list(out)[3:]==list(recipes()) and accepted==set(dictionary)
    return out
