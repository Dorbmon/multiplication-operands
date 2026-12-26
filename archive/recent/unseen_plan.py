"""Choose channels using separate digit prefixes, with the current unit held out."""
import itertools
import numpy as np
from attribution_plan import rank
from panel import DEV
from inside_plan import transitions
SIZES=(16,32,64,128,256,512,1024,2048,4096)
FOLDS=(0,5)

def train(unit,dev=False):
    x=sorted(DEV)if dev else range(1,10)
    return [[10*a+unit,10*b+unit] for a,b in itertools.permutations(x,2)]

def fold(n):return 5 if n%10<5 else 0
def rows_for(unit):
    return [q for q in transitions('test')if fold(q[0])==unit]

def masks(full,small,offsets):
    order=rank(full)
    old=rank(small)
    out={'null':order[:0],'all':order}
    for n in SIZES:
        idx=order[:n]
        out['keep'+str(n)]=idx
        out['drop'+str(n)]=order[n:]
        rng=np.random.default_rng(746108+n)
        out['random'+str(n)]=np.concatenate([
           lo+rng.choice(hi-lo,int(np.sum((lo<=idx)&(idx<hi))),replace=False)
           for lo,hi in offsets.values()])
        out['few'+str(n)]=old[:n]
    return out
