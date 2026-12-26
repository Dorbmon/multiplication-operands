"""Sites, calibration grid, and exact mask choice. Does not import torch."""
from itertools import combinations,product
from random import Random

import numpy as np
from competition_plan import HERE,LAYOUTS,PAIRS
from panel import DEV,EXCLUDE

SITES=("H8","M16","A",*(f"M{z}" for z in range(17,24)))
BIT={s:1<<i for i,s in enumerate(SITES)}
FULL=(1<<len(SITES))-1
# Original B, three ordinary controls (L,R,both), then three edits.
IDENTITY=("base","left_donor","right_donor","target","left","right","joint")
COMPONENTS=("cross","gate","norm")
PARTS=("dev",*LAYOUTS)
PREFIXES={"dev":LAYOUTS["original"],**LAYOUTS}

def rows(tag):
    if tag!="dev":
        return PAIRS[tag]()
    offered=[]
    for n,m in combinations(range(10,100),2):
        if n//10 not in DEV or m//10 not in DEV or n//10==m//10 or n%10==m%10:continue
        for b,d in combinations(range(2,10),2):
            if any(p in EXCLUDE for p in product((n,m),(b,d))):continue
            y=[n*b,m*b,n*d,m*d]
            if min(y)>=100 and all(len({x//v%10 for x in y})==4 for v in (100,10,1)):
                offered.append([n,b,m,d])
    assert len(offered)==335
    Random(706).shuffle(offered)
    cases=[]
    for i,(n,b,m,d) in enumerate(offered):
        if i%2:n,m=m,n
        if i//2%2:b,d=d,b
        cases.append([n,b,m,d])
    return cases


def choose(ids,gap,goals):
    assert ids.shape==gap.shape==(len(goals),FULL+1)
    assert np.isfinite(gap).all()
    hit=ids==np.asarray(goals)[:,None]
    held=(hit & hit[:,FULL,None]).sum(0)
    avg=gap.astype(np.float64).mean(0)
    order=lambda i:(i.bit_count(),-float(avg[i]),i)
    def pick(f):
        bound=min(avg[FULL],avg[0]+f*(avg[FULL]-avg[0]))
        ok=np.flatnonzero((held>=f*held[FULL]) & (avg>=bound))
        return min(map(int,ok),key=order)
    return dict(p90=pick(.90),p95=pick(.95),p99=pick(.99),best=min(BIT.values(),key=order))


def names(mask):
    return [s for s in SITES if mask&BIT[s]]


def plans(choice):
    # mode and focus specify what to do with a local non-additive write.
    d={"full":("mask",FULL),"none":("mask",0)}
    for k,v in choice.items():d[k]=("mask",v)
    for s in SITES:
        d["only_"+s]=("mask",BIT[s])
        d["omit_"+s]=("mask",FULL^BIT[s])
        if s!="H8":
            d["stop_"+s]=("stop",s)
            d["both_"+s]=("both",s)
    d["stop_all"]=("stop","all")
    for c in COMPONENTS:
        d[c]=("use",c)
        d["without_"+c]=("exclude",c)
    d["just_cross"]=("just","cross")
    d["except20"]=("exclude20","cross")
    return d
