"""Prespecified scalar grid and full-vocabulary exact scoring."""
import numpy as np
VALUES=tuple(range(75,201,5))

def correct(ids,nums):
    def check(x,y):
        return list(x[:len(str(y))+1])==[15+int(v)for v in str(y)]+[198]
    return np.asarray([check(x,y)for x,y in zip(ids,nums)])

def choose(o):
    n,b,d=np.asarray(o['cases']).T
    y=o['ids']
    ok=correct(y['clean'],n*b)&correct(y['target'],n*d)
    def rank(label,i):
        yes=correct(y[label+str(i)],n*d)
        return int((yes&ok).sum()),-abs(i-100),-i
    return {name:max(VALUES,key=lambda i:rank(name,i)) for name in ('gain','fixed')}
