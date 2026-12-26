"""Paired transfer between the two 32-block Qwen3.5 checkpoints."""
import gzip
import hashlib
import json
import random
import re

import numpy as np

from panel_shift import DATA, DIGIT, ROOT, Edit, sample
from checkpoints import PREFIX
from notation_plan import development

KEYS = ["q35m", "q35b"]
BLOCKS = [19, 23]
PAIR = (15, 11)
PREFIX_WORD = "Item\n"
NAMES = {"q35m": "4B", "q35b": "9B"}
GROUPS = 4
DIM = 256
NUMBERS = set("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
              "sixteen seventeen eighteen nineteen twenty thirty forty fifty sixty seventy eighty ninety "
              "hundred thousand million billion trillion".split())
SETS = ["native", "raw", "center", "wrong", "perm1", "perm2", "perm3", "switch", "span", "rest",
        "words", "scramble", "digits"]
ROUTES = ["full", "pair", "outside", "both"]


def donor(key):
    return KEYS[1-KEYS.index(key)]


def select(common):
    eligible = sorted((w,i) for w,i in common.items() if re.fullmatch("[a-z]{3,10}",w) and w not in NUMBERS)
    return [list(v) for v in random.Random(275041).sample(eligible,1280)]


def rows():
    return [list(x) for x in sample("test")]


def inputs():
    return [[n,d] for n in development() for d in range(1,10)]


def path_for_source(key):
    return DATA/("bridge_source_"+key+".npz")


def digest(key):
    return hashlib.sha256(path_for_source(key).read_bytes()).hexdigest()


def source(key):
    with np.load(path_for_source(key), allow_pickle=False) as f:
        info = json.loads(str(f['metadata']))
        arrays = {name:f[name].astype(np.float64) for name in ["native","words"]}
    assert info["key"]==key and info["blocks"]==BLOCKS and info["input"]==inputs()
    assert info["word_prefix"]==PREFIX_WORD and info["meta"]["prefix"]==PREFIX
    assert (info["meta"]["name"],info["meta"]["revision"])==DIGIT[key]
    assert len(info["alphabet"])==1280 and len({w for w,i in info["alphabet"]})==1280
    assert len({i for w,i in info["alphabet"]})==1280
    assert all(re.fullmatch("[a-z]{3,10}",w) and w not in NUMBERS for w,i in info["alphabet"])
    for name,n in [("native",261),("words",1280)]:
        v = arrays[name]
        assert v.shape==(2,n,GROUPS,DIM) and np.isfinite(v).all()
        assert not (v.astype('f4').view('u4')&65535).any()
    tables = arrays["native"].reshape(2,29,9,GROUPS,DIM).mean(1)
    return tables,arrays["words"],info


def plans():
    out = {"identity":[Edit(19,"R",src=0)],"sham":[Edit(19,"v",src=0)],
           "actual":[Edit(19,"v")],"actual_both":[Edit(j,"v") for j in BLOCKS],
           "replay":[Edit(19,"v")],"later":[Edit(19,"v",when="later")]}
    for name in SETS:
        for r in ROUTES:
            heads = {"full":None,"both":None,"pair":PAIR,
                     "outside":tuple(i for i in range(16) if i not in PAIR)}[r]
            out[name+"_"+r] = [Edit(i,"v",heads) for i in (BLOCKS if r=="both" else [19])]
    return out


def load(key):
    return json.loads(gzip.decompress((DATA/("bridge_"+key+".json.gz")).read_bytes()))


def centered(x):
    return x-x.mean(axis=0)


def scaled(x, ref):
    q = np.linalg.norm(x)
    assert q > 1.e-12
    return x*(np.linalg.norm(ref)/q)


def orthogonal(x,y):
    # Maximize trace((x W)^T y) subject to W^T W = I.
    a,s,b = np.linalg.svd(x.T@y, full_matrices=False)
    w = a@b
    assert np.max(np.abs(w.T@w-np.eye(DIM)))<1.e-10
    assert abs(np.sum((x@w)*y)-s.sum())<1.e-8*max(1,s.sum())
    return w


def cosine(x,y):
    def unit(z):
        return z/np.linalg.norm(z,axis=-1,keepdims=True)
    return unit(x)@unit(y).T


def proposals(x,y,p,q,j,h):
    """Donor and local 9 by 256 means, followed by paired alphabetic values."""
    assert x.shape==y.shape==(9,DIM) and p.shape==q.shape==(1280,DIM)
    x0,y0 = centered(x),centered(y)
    zero = y.mean(0)
    p0,q0 = centered(p[:1024]),centered(q[:1024])
    p1,q1 = p[1024:]-p[:1024].mean(0),q[1024:]-q[:1024].mean(0)
    shuffle = np.random.default_rng(342513).permutation(1024)
    w = orthogonal(p0,q0)
    r = orthogonal(p0[shuffle],q0)
    oracle = orthogonal(x0,y0)
    letter = {}
    for name,rotated in [("direct",p1),("words",p1@w),("scramble",p1@r)]:
        scores = cosine(rotated,q1)
        letter[name] = dict(hit=int((scores.argmax(1)==np.arange(256)).sum()),cosine=float(scores.trace()/256))
    _,s,b = np.linalg.svd(y0, full_matrices=False)
    assert s[8]<1.e-7*s[7] and s[7]>1.e-7*s[0]
    sub = (x0@b[:8].T)@b[:8]
    rem = x0-sub
    assert abs(np.sum(sub*rem))<1.e-10*np.sum(x0*x0)
    edits = {"native":y,"raw":x,"center":zero+scaled(x0,y0)}
    edits["wrong"] = np.roll(edits["center"],-1,axis=0)
    for k in range(3):
        rng = np.random.default_rng([79162+k,j,h])
        edits["perm"+str(k+1)] = zero+scaled(x0[:,rng.permutation(DIM)],y0)
    edits.update(span=zero+scaled(sub,y0),rest=zero+scaled(rem,y0),
                 words=zero+scaled(x0@w,y0),scramble=zero+scaled(x0@r,y0),
                 digits=zero+scaled(x0@oracle,y0))
    return edits,dict(alphabet=letter,projected=float(np.sum(sub*sub)/np.sum(x0*x0)),
                      scale=float(np.linalg.norm(y0)/np.linalg.norm(x0)))


def assemble(key):
    x,p,pr = source(donor(key))
    y,q,qr = source(key)
    assert pr["alphabet"]==qr["alphabet"] and pr["meta"]["digits"]==qr["meta"]["digits"]
    bank = np.empty((len(SETS),*x.shape))
    details = []
    for j,layer in enumerate(BLOCKS):
        for h in range(GROUPS):
            ops,stats = proposals(x[j,:,h],y[j,:,h],p[j,:,h],q[j,:,h],layer,h)
            base = y[j,:,h].mean(0)
            source_h = 5-h if h in (2,3) else h
            ops["switch"] = base+scaled(centered(x[j,:,source_h]),centered(y[j,:,h]))
            assert set(ops)==set(SETS)
            for i,op in enumerate(SETS):
                v = ops[op]
                assert v.shape==(9,DIM) and np.isfinite(v).all()
                bank[i,j,:,h] = v
                if op!="raw":
                    assert np.max(np.abs(v.mean(0)-base))<1.e-9
                    assert abs(np.linalg.norm(centered(v))-np.linalg.norm(centered(y[j,:,h])))<1.e-8
            details.append(dict(layer=layer,group=h,**stats))
    return bank.astype(np.float32),details
