"""Source interventions on the last recurrent attention update of Qwen4."""
import numpy as np
from plan import DEV,grid
SITE=38
N_HEADS=32
GROUPS=(1,2,4,8,16)
PARTS=['query','key','value','decay','write','gate','inject']
CODES={k:1<<i for i,k in enumerate(PARTS)}
CODES.update(qkv=7,controls=24,core=31,output=63,all=127)

def development_pairs():
    a=grid()
    rows=[(i,j)for i,(n,b)in enumerate(a)if n//10 in DEV for j,(m,d)in enumerate(a)
          if m==n and n*b//100!=m*d//100]
    assert len(rows)==1128
    return np.array(rows)

def selection():
    return dict(full={},**{'h'+str(h):{'heads':[h]}for h in range(N_HEADS)})

def controls(order):
    assert sorted(order)==list(range(N_HEADS))
    plans={'same':{'base':True},'full':{},'frozen':{'hold':CODES['all']}}
    for k in CODES:
        if k=='all':continue
        plans['hold_'+k]=dict(hold=CODES[k])
        plans['only_'+k]=dict(hold=CODES['all']-CODES[k])
    for n in GROUPS:
        plans['hold'+str(n)]=dict(heads=order[:n])
        plans['only'+str(n)]=dict(heads=order[n:])
        plans['z'+str(n)]=dict(gate=order[:n])
        plans['core'+str(n)]=dict(core=order[:n])
    plans.update(heads=dict(heads=order),allgate=dict(gate=order),allcore=dict(core=order))
    for prefix,base in [('native',True),('swap',False)]:
        for source in ('right','lag','memory','both','equals','prompt'):
            plans[prefix+'_'+source]=dict(source=source,base=base)
    return plans

def choose(index,ans,meta,clean):
    facts=np.asarray(grid())
    h=facts.prod(1)//100
    a,b=index.T
    keep=(np.asarray(clean)==np.array(meta['digits'])[h])
    valid=keep[a]&keep[b]
    assert valid.any()
    ids=np.arange(len(a))
    def mean(k):
        q=np.asarray(ans['scores'][k])
        return float((q[ids,h[b]]-q[ids,h[a]])[valid].mean())
    base=mean('full')
    delta=[mean('h'+str(i))-base for i in range(N_HEADS)]
    order=sorted(range(N_HEADS),key=lambda i:(-delta[i],i))
    return dict(gain=delta,order=order,eligible=int(valid.sum()))
