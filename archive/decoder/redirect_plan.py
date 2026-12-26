"""Changes in the output map used to convey the same right-operand value."""
from dataclasses import dataclass
from itertools import combinations
import numpy as np

H = tuple(str(h) for h in range(7,14))
SINGLE = (*H, "axis")
PAIRS = {a+"-"+b:(a,b) for a,b in combinations(H,2)}
MODES = ("pool","equal","negative")

def maps(w):
    x = np.asarray(w,dtype="f8")
    assert x.shape==(7,896,64)
    out = dict(zip(H,x,strict=True))
    # The axis uses H9..13 only. Rank by energy through the origin.
    f = x[2:].reshape(5,-1)
    mag = np.linalg.norm(f,axis=1,keepdims=True)
    y = f/mag
    e,u = np.linalg.eigh(y@y.T)
    assert e[-1]>e[-2]+1.e-8
    direction = (y.T@u[:,-1])/np.sqrt(e[-1])
    direction *= np.sign(f[0]@direction)*mag[0,0]
    assert np.isclose(np.linalg.norm(direction),mag[0,0])
    out["axis"] = direction.reshape(896,64)
    for key,(a,b) in PAIRS.items():
        d = out[a]-out[b]
        q = np.linalg.qr(d)[0]
        out[key] = out[a]-q@(q.T@out[a])
        assert np.allclose(out[key],out[b]-q@(q.T@out[b]))
    return out

@dataclass(frozen=True)
class Send:
    name:str
    how:str
    ordinary:bool
    route:str=""

def plans(ordinary):
    out = {k:Send(k,"plain",ordinary) for k in ("base","pair")}
    if not ordinary:
        out.update({h+"_native":Send(h,"native",False) for h in H})
    for h in SINGLE:
        for how in MODES:out[h+"_"+how]=Send(h,how,ordinary)
    if not ordinary:
        for h in PAIRS:
            for how in MODES[:2]:out[h+"_"+how]=Send(h,how,False)
    return out
