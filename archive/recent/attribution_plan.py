"""Selection and controls for lag-one changes. No task answers required."""
import numpy as np
MIDPOINTS=8
def sizes(width):
    return [2**j for j in range((width-1).bit_length())]+[width]
def pick(curve):
    limit=curve[-1]+.10
    return next(i for i,q in enumerate(curve)if q<=limit)
def rank(x):return np.argsort(-np.asarray(x),kind='stable')
def sets(score,energy,offsets,count):
    a=rank(score)[:count]
    other=rank(score)[count:]
    by_layer=np.array(energy).copy()
    selections={'null':np.array([],dtype=int),'all':np.arange(len(score)),
             'chosen':a,'rest':other,'abs':rank(np.abs(score))[:count],
             'pooled':rank(energy)[:count]}
    rng=np.random.default_rng(42929)
    samples=[[]for _ in range(5)]
    for i,(lo,hi)in offsets.items():
        by_layer[lo:hi]/=by_layer[lo:hi].sum()
        n=int(np.sum((lo<=a)&(a<hi)))
        for row in samples:row.extend(rng.choice(hi-lo,n,replace=False)+lo)
    selections['balanced']=rank(by_layer)[:count]
    for j,v in enumerate(samples):selections['random'+str(j)]=np.array(v)
    return selections

def unpack(text,shape):
    import base64
    buf=base64.b64decode(text,validate=True)
    x=np.frombuffer(buf,dtype='<u2').reshape(shape)
    z=(x.astype(np.uint32)<<16).view(np.float32)
    assert np.isfinite(z).all()
    return z
