"""Fixed design for the signed contribution of earlier-token reads."""
import numpy as np
from receiver_plan import READ
def selected(z,rows):
    n,b=np.asarray(rows).T
    h=n*b//100
    ix=(h>=2)&(h<=7)
    p=np.asarray(z['sources'])[ix].sum(2).mean(0)
    return dict(heads=np.argsort(-p,kind='stable')[:3].tolist(),means=p.tolist(),N=int(ix.sum()))
def plans(heads):
    all_heads=list(range(14))
    rest=[i for i in all_heads if i not in heads]
    candidates={'q':('q',all_heads),'k':('k',all_heads),'v':('v',all_heads),
        'kv':('kv',all_heads),'qkv':('qkv',all_heads),'top':('q',heads),
        'read':('q',list(READ)),'other':('q',rest)}
    out={k:(False,*v)for k,v in candidates.items()}
    for k in ('q','k','v','kv','qkv','top','other','read'):out['mean_'+k]=(True,*candidates[k])
    return out
