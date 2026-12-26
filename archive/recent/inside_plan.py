"""Tens changes at the units position, before any arithmetic operator."""
import itertools
import numpy as np
from fixed_plan import SITES
from panel import DEV

def transitions(label):
    tens=[j for j in range(1,10)if(j in DEV)==(label=='dev')]
    return [[10*a+u,10*c+u]for a,c in itertools.permutations(tens,2)for u in range(10)]

def scans(site):
    allsites=list(range(site))
    moves={'null':[],'all':allsites}
    moves.update({'one'+str(i):[i]for i in allsites})
    moves.update({'omit'+str(i):[j for j in allsites if j!=i]for i in allsites})
    moves.update({'before'+str(i):list(range(i))for i in allsites[1:]})
    return moves

def metrics(x):
    s=np.array(x['stats'],dtype=np.float64)
    assert s.shape==(len(x['rows']),len(x['plans']),3)and np.isfinite(s).all()
    assert np.all(s[:,:,:2]>=0)
    var=np.asarray(x['delta'])
    assert np.min(var)>0
    denom=float(var.sum())
    result={}
    for k,c in zip(x['plans'],s.sum(0)):
        err,norm,dot=c/denom
        assert abs(err-(norm-2*dot+1))<.0001
        result[k]=dict(error=float(err),scale=float(norm),parallel=float(dot))
    assert abs(result['null']['error']-1)<1e-6 and result['all']['error']==0
    return result

def select(o):
    m=metrics(o)
    return min(range(o['site']),key=lambda i:m['one'+str(i)]['error'])
