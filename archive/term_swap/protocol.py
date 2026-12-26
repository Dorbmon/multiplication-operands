"""Fold generation and outcomes of equal-answer term interventions. CPU only."""
import importlib.util
from pathlib import Path
import itertools
import random

ROOT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('term_original_panel',ROOT.parent/'decomposition'/'panel.py')
old=importlib.util.module_from_spec(spec)
spec.loader.exec_module(old)
facts=old.facts
terms=old.terms

SITE={'q25':19,'q35s':17}
FIRST={'q25':16,'q35s':15}
FOLDS=(0,1,2)
SEED=760
STEPS=192
RANK=8
BATCH=64
def fold_ids():
    from collections import Counter
    sizes=Counter(n*b//10 for n,b in facts())
    lookup={}
    rng=random.Random(40625)
    for h in range(1,10):
        group=sorted((p for p in sizes if p//10==h),key=lambda p:(-sizes[p],p))
        for i in range(0,len(group),3):
            digits=list(FOLDS)
            rng.shuffle(digits)
            lookup.update(zip(group[i:i+3],digits))
    return [lookup[n*b//10]for n,b in facts()]

def labels(f,g,offset=0):
    t,k=terms(*f,offset)
    p,q=terms(*g,offset)
    return [t+k,p+k,t+q,p+q]

def group(f,g):
    n,b=f
    m,d=g
    if b==d or n//10==m//10 or n%10==m%10:return
    v=labels(f,g)
    if min(v)//10!=max(v)//10:return
    if len(set(v))==4:return 'separate'
    if v[0]==v[3]and len(set(v))==3:
        return 'identical' if n*b==m*d else 'same_tens'

def select(fold):
    f=facts()
    split=fold_ids()
    out={'train':[],'separate':[],'identical':[],'same_tens':[]}
    for i,j in itertools.permutations(range(len(f)),2):
        dev=split[i]!=fold
        if dev!=(split[j]!=fold):continue
        tag=group(f[i],f[j])
        if not tag:continue
        if dev:
            if tag=='separate':out['train'].append([i,j])
        else:out[tag].append([i,j])
    return out

def compete(f,g):
    a=labels(f,g)
    z=labels(f,g,1)
    assert a[::3]==z[::3]
    v=a+z[1:3]
    return len({y%10 for y in v})==len(set(a))+2

def aligned(f,g):
    z=labels(f,g,1)
    return compete(f,g) and min(z)//10==max(z)//10

def train_sites(key):return list(range(FIRST[key],25))
