"""Pure definitions and decoding of archived bfloat16 values at U."""
import base64
import numpy as np
from inside_plan import metrics
from scoring import load
Q=1
K=2
V=4
STATE=8
SOFT=16
CONV=Q|K|V
EVERY=CONV|STATE|SOFT

def two(key):
    o=load(key+'_inside')
    d=o['dev']
    m=metrics(d)
    return sorted(range(d['site']),key=lambda i:m['one'+str(i)]['error'])[:2]
def plans(site,chosen):
    out={'null':[0]*site,'all':[EVERY]*site}
    for k in range(1,EVERY):out['bits'+str(k)]=[k]*site
    arms={'all':EVERY,'conv':CONV,'state':STATE,'soft':SOFT,'value':V,'qk':Q|K}
    for label,j in [('one',chosen[:1]),('two',chosen)]:
        for name,k in arms.items():out[label+'_'+name]=[k if i in j else 0 for i in range(site)]
    return out
def unpack(d):
    # Each bfloat16 is the upper 16 bits of a float32.
    buf=base64.b64decode(d['packed'],validate=True)
    shape=(len(d['rows']),len(d['plans'])+2,len(d['values'][0][0]))
    x=np.frombuffer(buf,'<u2').reshape(shape)
    return (x.astype(np.uint32)<<16).view(np.float32)
def pack(arr):
    x=np.asarray(arr,dtype=np.float32)
    y=x.view(np.uint32)
    assert not (y&65535).any()
    return base64.b64encode((y>>16).astype('<u2').tobytes()).decode()
