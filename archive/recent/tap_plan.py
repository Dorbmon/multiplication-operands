"""Label-free selection of the convolution coordinates used to assemble a number."""
import numpy as np
from fixed_plan import grid

def tens():
    return sorted({n//10 for n,_ in grid()})

def foil(a):
    digits=tens()
    return digits[(digits.index(a)+1)%len(digits)]

def channel_plan(energy):
    x=np.array(energy,dtype=np.float64)
    assert np.isfinite(x).all() and np.min(x)>=0 and np.sum(x)>0
    order=np.argsort(-x,kind='stable')
    v=x[order].cumsum()
    n=int(np.searchsorted(v,.95*v[-1]))+1
    sizes={'top001':.001,'top01':.01,'top05':.05}
    groups={k:order[:max(1,int(np.ceil(len(x)*fraction)))] for k,fraction in sizes.items()}
    groups['top']=order[:n]
    groups['rest']=order[n:]
    rng=np.random.default_rng(19228)
    for i in range(3):
        groups['random'+str(i)]=rng.choice(len(x),n,replace=False)
    return groups

def choices():
    return ['unchanged','full','top001','top01','top05','top','rest','random0','random1','random2']

def modes():
    return ['null','sham','pair','realU','lagT','wrong']+choices()

def natural():
    return ['base','target','sham','reverse','early','middle','late','qk','stop','through','T','U','TU','withT']+choices()[1:]
