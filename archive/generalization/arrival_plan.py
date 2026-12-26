"""Compensated expressions, diagnostic readouts and head selection."""
from itertools import combinations, product
from collections import defaultdict
import gzip
import json
import random
import numpy as np

from cuts_plan import DATA, ROOT, PREFIX, cases, words

HEAD = tuple(range(14))
PAIRS = list(combinations(HEAD,2))
SITES = {"inner":14,"outer":16}
MODES = ("screen","replay","new")
QUESTIONS = [(q,t) for q in (1,2) for t in (0,1)]
BASE = ["base","source","early","original","alt","literal","late","forced"]


def terms(row):
    a,b,c,e,f,u,v,g = row
    assert a*b+c==e*f+g==u+v+g
    return a*b,e*f,c,g


def extra():
    old = {terms(v)[:3] for v in cases()}
    opt = defaultdict(list)
    for a,b,e,f,u in product(range(2,10),repeat=5):
        p,q = a*b,e*f
        v = q-u
        if not (2<=v<=9) or p==q or a*v==q:
            continue
        if a+b==p or e+f==q or u*v==q:
            continue
        if len({a,e,u})<3 or len({b,f,v})<3:
            continue
        for c in range(1,10):
            g = p+c-q
            if not (1<=g<=9) or min(p+c,q+c,p+g)<10:
                continue
            if (p,q,c) in old or (q,p,g) in old:
                continue
            opt[p,q,c].append([a,b,c,e,f,u,v,g])
    rng = random.Random(67498)
    out = [rng.choice(v) for k,v in sorted(opt.items())]
    assert len(out)==80 and len({terms(x)[:3] for x in out})==80
    return out


def rows(mode):
    assert mode in MODES
    return extra() if mode=="new" else cases()


def request(row,task,q,rev):
    p,x,c,g = terms(row)
    s = words(row)
    pair = [s[0],s[q]]
    y = p+c
    take_outer = rev^(task=="outer")
    k = 5 if take_outer else q+2
    y1 = p+g if take_outer else x+c
    assert y!=y1 and 9<=y1<100
    return pair[rev],pair[rev^1],s[k],y,y1


def short(heads):
    return "H"+"_".join(map(str,heads))


def arms(task,selected=None):
    # Value is (receiving heads, receiving positions, retain donor segment).
    positions = "RED" if task=="inner" else "ED"
    choices = {"all":[list(HEAD),positions,False],"both":[list(HEAD),positions,True],
               "none":[[],positions,False],"after":[[],positions,True]}
    for t in range(1,len(positions)):
        for group in combinations(positions,t):
            win = "".join(group)
            choices["to_"+win] = [list(HEAD),win,False]
    for i in HEAD:
        for omit,keep in product((0,1),repeat=2):
            name = ("with_" if keep else "")+("lose_" if omit else "")+short([i])
            h = [j for j in HEAD if (i!=j)==bool(omit)]
            choices[name] = [h,positions,bool(keep)]
    if selected is None:
        for h in PAIRS:
            choices[short(h)] = [list(h),positions,False]
    else:
        for other,spec in selected.items():
            h = spec["pair"]
            for omit in [0,1]:
                hs = [j for j in HEAD if (j not in h)==bool(omit)]
                choices[other+("_minus" if omit else "_pair")] = [hs,positions,False]
    return choices


def read(mode,task):
    return json.loads(gzip.decompress((DATA/("arrival_"+mode+"_"+task+".json.gz")).read_bytes()))


def answers(raw):
    groups = raw["rows"]
    assert raw["names"]==BASE+list(raw["arms"])
    array = np.array(raw["ids"])
    assert array.shape==(len(raw["names"]),len(groups),4,3)
    a = np.array([[request(x,raw["task"],q,r)[3:] for q,r in QUESTIONS] for x in groups])
    def correct(t):
        # Vocabulary IDs 15..24 for digits, 198 for newline.
        y = np.stack([np.where(t<10,t,t//10)+15,np.where(t<10,198,t%10+15),np.full_like(t,198)],2)
        hit = array==y
        return hit[...,0]&hit[...,1]&(hit[...,2]|(t<10))
    b = dict(zip(raw["names"],correct(a[:,:,0])))
    y = dict(zip(raw["names"],correct(a[:,:,1])))
    strict = (b["original"]&b["alt"]&y["literal"]).all(1)
    return y,strict


def choose():
    results = {}
    for task in SITES:
        raw = read("screen",task)
        assert raw["rows"]==rows("screen") and raw["arms"]==arms(task)
        hits,_ = answers(raw)
        def rank(h):
            y = hits[short(h)]
            return -int(y.all(1).sum()),-int(y.sum()),h
        results[task] = dict(single=min(([i] for i in HEAD),key=rank),pair=list(min(PAIRS,key=rank)))
    return results
