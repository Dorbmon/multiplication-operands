"""Fixed controls for number-word transfer without shared calibration examples."""
import gzip
import json
import hashlib
import numpy as np

from bridge_plan import (BLOCKS, DATA, DIM, GROUPS, KEYS, NAMES, PREFIX_WORD, ROOT,
                         centered, digest, donor, rows, source)
from notation_plan import SETS

LINK = {"local19":"native_full","raw19":"raw_full","adjusted19":"center_full",
        "local":"native_both","raw":"raw_both","adjusted":"center_both"}
CONTROLS = ["base","target","sham"]
EXTRA = ["unpaired","selfword","offset"]
TYPES = ["direct","scaled"]
ARMS = [*LINK,*EXTRA,*[t+"_"+name for name in SETS for t in TYPES]]


def path(k):
    return DATA/("spelling_"+k+".npz")


def signatures():
    return {k:[digest(k),hashlib.sha256(path(k).read_bytes()).hexdigest()] for k in KEYS}


def spellings(k):
    with np.load(path(k),allow_pickle=False) as f:
        raw = json.loads(str(f["metadata"]))
        vec = f["values"].astype(np.float64)
    assert raw["key"]==k and raw["meta"]==source(k)[2]["meta"]
    assert raw["symbols"]==SETS and raw["prefix"]==PREFIX_WORD and raw["blocks"]==BLOCKS
    assert list(raw["tokens"])==list(SETS) and all(len(v)==9 for v in raw["tokens"].values())
    assert len({i for v in raw["tokens"].values() for i in v})==9*len(SETS)
    assert raw["tokens"]["ascii"]==raw["meta"]["digits"][1:]
    assert vec.shape==(len(SETS),2,9,GROUPS,DIM) and np.isfinite(vec).all()
    assert not (vec.astype("f4").view("u4")&65535).any()
    return dict(zip(SETS,vec,strict=True)),raw["tokens"]


def moments(x):
    assert x.ndim==4 and x.shape[2:]==(GROUPS,DIM)
    m = x.mean(1,keepdims=True)
    rms = np.sqrt(np.mean(np.sum((x-m)**2,axis=-1,keepdims=True),axis=1,keepdims=True))
    assert np.isfinite(rms).all() and np.min(rms)>0
    return m,rms


def bank(key):
    other = donor(key)
    local,x,ls = source(key)
    raw,y,rs = source(other)
    assert ls["alphabet"]==rs["alphabet"]
    lt,_ = spellings(key)
    rt,_ = spellings(other)
    ids = [i for w,i in ls["alphabet"]]
    assert set(ids[:512]).isdisjoint(ids[512:1024])
    mu,sig = moments(local)
    other_mu,other_sig = moments(raw)
    adjusted = mu+(raw-other_mu)*(sig/other_sig)
    assert np.allclose(moments(adjusted)[0],mu) and np.allclose(moments(adjusted)[1],sig)
    local_mean,local_rms = moments(x[:,512:1024])
    donor_mean,donor_rms = moments(y[:,:512])
    gain = local_rms/donor_rms
    adjust = lambda v:local_mean+(v-donor_mean)*gain
    assert np.allclose(moments(adjust(y[:,:512]))[1],local_rms)
    v = dict(local19=local,raw19=raw,adjusted19=adjusted,local=local,raw=raw,adjusted=adjusted,
             unpaired=adjust(raw),selfword=lt["word"],offset=np.roll(adjust(rt["word"]),-1,axis=1))
    for name,z in rt.items():
        v["direct_"+name] = z
        v["scaled_"+name] = adjust(z)
    assert list(v)==ARMS
    return np.stack(list(v.values())).astype("f4"),gain[:,0,:,0]


def load(key):
    return json.loads(gzip.decompress((DATA/("cross_words_"+key+".json.gz")).read_bytes()))
