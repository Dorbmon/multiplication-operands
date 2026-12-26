"""Independent changes to the tens and the units of a multiplicand."""
import itertools
import random
from panel import DEV,EXCLUDE
from fixed_plan import SITES

def four(n,b,m):
    return [(x,b)for x in (n,10*(m//10)+n%10,10*(n//10)+m%10,m)]

def panel():
    tens=[i for i in range(1,10)if i not in DEV]
    options=[]
    for a,c in itertools.combinations(tens,2):
        for u,w in itertools.combinations(range(10),2):
            for b in range(2,10):
                g=four(10*a+u,b,10*c+w)
                if any(n*r<100 or(n,r)in EXCLUDE for n,r in g):continue
                if len({(n*r//10)%10 for n,r in g})!=4:continue
                options.append(g)
    assert len(options)==2239
    chosen=random.Random(18701).sample(options,200)
    return [[g[j%4][0],g[0][1],g[3-j%4][0]]for j,g in enumerate(chosen)]

# First coordinate indexes the source for the tens value. Second for the units.
# -1 keeps the recipient. 0 forces a self-copy as a negative control.
MOVES={'T':(3,-1),'U':(-1,3),'both':(3,3),'local':(-1,2),'context':(-1,1),
       'split':(3,2),'same_U':(3,1)}
def plan(key):
    sites=SITES[key]
    out={'sham':{i:(0,0)for i in sites}}
    for k,v in MOVES.items():
        out[k]={i:v for i in sites}
        if len(sites)>1:
            for label,i in zip(['first','second'],sites):out[label+'_'+k]={i:v}
    if len(sites)>1:
        i,j=sites
        for k,v in [('T_U','U'),('T_local','local')]:
            out[k]={i:MOVES['T'],j:MOVES[v]}
            out[k+'_reverse']={i:MOVES[v],j:MOVES['T']}
    return out
