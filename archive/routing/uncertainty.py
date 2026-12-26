"""Sensitivity to sampling left inputs. Keep all directions together."""
import numpy as np
def paired(keys,x,y,ok,seed=140716):
    keys=np.asarray(keys)
    x=np.asarray(x,dtype=bool)
    y=np.asarray(y,dtype=bool)
    good=np.asarray(ok,dtype=bool)
    assert x.shape==y.shape==good.shape==keys.shape
    labels=np.unique(keys[good])
    positive=good&x&~y
    negative=good&~x&y
    diff=np.asarray([int(positive[keys==v].sum())-int(negative[keys==v].sum()) for v in labels])
    samples=np.asarray([int(good[keys==v].sum())for v in labels])
    rng=np.random.default_rng(seed)
    selected=rng.integers(0,len(labels),size=(10000,len(labels)))
    values=diff[selected].sum(1)/samples[selected].sum(1)
    return dict(gain=int(positive.sum()),loss=int(negative.sum()),n=int(good.sum()),
                left=len(labels),better=int((diff>0).sum()),worse=int((diff<0).sum()),
                difference=float(diff.sum()/samples.sum()),interval=np.quantile(values,[.025,.975]).tolist())
