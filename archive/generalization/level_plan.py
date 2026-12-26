"""Vary centered gain separately from the origin and directions at Qwen3.5 A19."""
import gzip
import json
from itertools import product
import numpy as np
from bridge_plan import DATA, ROOT, KEYS, NAMES, DIM, GROUPS, Edit, digest, donor, rows, source

BITS = "MLD"
GAIN = [.25,.5,.75,1.,1.5,2.,3.,4.]
MASKS = list(product([0,1],repeat=3))


def label(bits):
    return "".join(k for k,v in zip(BITS,bits,strict=True) if v) or "local"


def scale(z):
    return f"x{int(z*100)}"


def shifted(k):
    return "shift_"+k


def tags():
    return [label(t) for t in MASKS]+[shifted(k) for k in ("MD","MLD")]+[
        key for v in GAIN for key in [scale(v),shifted(scale(v))]]


def values(key):
    # axes: model, digit, KV group, coordinate
    x = np.stack([source(k)[0][0] for k in [key,donor(key)]])
    assert x.shape==(2,9,GROUPS,DIM)
    m = x.mean(1,keepdims=True)
    l = np.sqrt(np.sum((x-m)**2,axis=(1,3),keepdims=True))
    d = (x-m)/l
    assert np.max(abs(d.mean(1)))<1e-12
    v = {label((a,b,c)):m[a]+l[b]*d[c] for a,b,c in MASKS}
    for j in ("MD","MLD"):
        v[shifted(j)] = np.roll(v[j],-1,axis=0)
    for g in GAIN:
        v[scale(g)] = m[0]+(x[0]-m[0])*g
        v[shifted(scale(g))] = np.roll(v[scale(g)],-1,axis=0)
    assert np.allclose(v["local"],x[0]) and np.allclose(v["MLD"],x[1])
    assert np.array_equal(v[scale(1.)].astype("f4"),v["local"].astype("f4"))
    assert list(v)==tags()
    return np.array(list(v.values()),dtype="f4")


def plans():
    return {"identity":[Edit(19,"R",src=0)],"sham":[Edit(19,"v",src=0)],
            "actual":[Edit(19,"v")],"replay":[Edit(19,"v")],"later":[Edit(19,"v",when="later")],
            **{k:[Edit(19,"v")] for k in tags()}}


def load(key):
    return json.loads(gzip.decompress((DATA/("level_"+key+".json.gz")).read_bytes()))
