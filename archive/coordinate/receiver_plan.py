"""Specify the late heads, sign controls and the two directions of every shift."""
import numpy as np
from plan import DEV,grid,CONTROL,continuations

READ=(0,4,6)
COMP=tuple(j for j in range(14) if j not in READ)
VALUES=tuple(range(10,101,10))
STEPS=(10,25,50,75,100)
OMIT=(7,8,16,17,18,19,20,21)
def rows(kind):
    if kind=='native':return [(n,b)for n,b in grid() if n//10 not in DEV]
    return continuations(kind)

def names(kind):
    out=['clean','sham']
    if kind=='native':
        out+=['mean','overall','projected','omit','reverse','pc1','pc4','low','high']
        for step in STEPS:
            for key in (['p','first','value','high','carry','pc1']+['random'+str(i)for i in CONTROL]if step==50 else ['p']):
                for sign in (-1,1):out.append(key+str(sign*step))
    else:
        out+=['target','right']
        if kind=='dev':out+=['sign'+str(k) for k in VALUES]
        else:
            out+=['graph','coord','minus','digit','sign','wrong_sign','mean','absolute','preserve','absolute_PC',
               'without','only20','K','V','rest','all','alternate_slope','drop','size','true','negative']
            for i in READ:out+=['head'+str(i),'without'+str(i)]
            out+=['omit'+str(i)for i in OMIT]
    return out

def target(p):return np.array([[int(z)+15 for z in str(i)]+[198]for i in p])
def pick(d):
    n,b,c=np.array(rows('dev')).T
    ids={k:np.array(y)for k,y in d['ids'].items()}
    ok=(ids['clean']==target(n*b)).all(1)&(ids['target']==target(n*c)).all(1)
    scores=[int(((ids['sign'+str(s)]==target(n*c)).all(1)&ok).sum())for s in VALUES]
    return dict(choice=VALUES[int(np.argmax(scores))],n=int(ok.sum()),scores=scores)
