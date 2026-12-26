"""The fixed-prompt arithmetic grid. The only variable inputs are table indices."""
from panel import DEV,EXCLUDE

SITES={'q25':[16],'q35s':[15,19],'q35m':[19,23],'q35b':[19,23]}
BACKGROUNDS={'small':(24,5),'large':(86,9)}

def grid():
    rows=[[n,b]for n in range(10,100)if n//10 not in DEV for b in range(1,10)if (n,b)not in EXCLUDE]
    assert len(rows)==539 and sum(n*b>=100 for n,b in rows)==398
    return rows

def plan(key):
    sites=SITES[key]
    out=dict(null={},sham={})
    for label in ['pair','mean','add','left','right']:out[label]={i:label for i in sites}
    if len(sites)>1:
        for label,i in zip(['first','second'],sites):out[label]={i:'pair'}
    return out
