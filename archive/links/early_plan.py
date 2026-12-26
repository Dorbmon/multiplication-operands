"""Select a sparse computation using only the input-side multiplier values."""
import numpy as np

def layers(mask):return [i for i in range(16) if mask>>i&1]
def select(errors):
    t=np.asarray(errors)
    assert t.shape==(65536,) and np.isfinite(t).all() and t.min()>=0
    best={str(k):None for k in range(17)}
    for i,x in enumerate(t):
        j=str(i.bit_count())
        if best[j]is None or x<t[best[j]]:best[j]=i
    choice=next((i for i in best.values()if t[i]<=.10),int(t.argmin()))
    return dict(best=best,chosen=choice,selected=layers(choice))
