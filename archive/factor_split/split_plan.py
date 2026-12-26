"""Arithmetic and mask definitions. No accelerator dependencies."""
from pathlib import Path
import gzip,json,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
DATA=ROOT/'data'
sys.path.insert(0,str(ROOT.parent/'sparse'))
from sparsity import PROMPTS,TAGS,DEV,DEMO,match
SEEDS=(760,761,762)
SPECS={'common':(1,1,8,4),'narrow':(1,2,8,4),'ambient':(1,2,64,8),'timed':(3,2,64,8)}
STEPS=256
BATCH=48
RATE=.02
def load(k):return json.load(gzip.open(DATA/(k+'.json.gz')))
def targets(n,b,d):
    x=10*(n//10)
    return (n*b,n*d,x*d+(n-x)*b,x*b+(n-x)*d,(x-10)*d+(n-x+10)*b,(x-10)*b+(n-x+10)*d)

def cases(split):
    q=[]
    for n in range(10,100):
        if (n//10 in DEV)!=(split=='dev'):continue
        for b in range(1,10):
            for d in range(1,10):
                t=targets(n,b,d)
                if (n,b)in DEMO or (n,d)in DEMO:continue
                if min(t)<100 or max(t)>=1000 or (n*b)%10==(n*d)%10:continue
                if len(set(a//10%10 for a in t))==6:q.append([n,b,d])
    assert len(q)=={'dev':382,'test':672}[split]
    return q

def codes(rows):
    v=np.asarray([targets(*r)for r in rows])
    return np.stack([v//100,v//10%10,v%10],2)+15
def name(spec,seed,offset):
    return spec+'_'+str(seed)+'_'+str(offset)
def basis_keys():
    for spec in SPECS:
        for seed in SEEDS:
            for offset in range(2):
                yield spec,seed,offset
