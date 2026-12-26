"""Hold all subsequent updates constant at every prefix of the late computation."""
import numpy as np
import torch
import time
from path_plan import NAMES
from plan import summary
from interchange import hooks

def forward(r,ids,activation):
    B=r.bs
    num=len(ids)//B
    assert num*B==len(ids)
    x=r.edit(ids,activation)
    states=[x[:,-1].clone()]
    for j in r.suffix:
        layer=r.s.layers[j]
        tmp=[]
        def state(m,a,y):
            tmp.append(y[1][:,-1].clone())
        with hooks()as add:
            add(layer.mlp_hyper_connection,state)
            for off,t in enumerate(x.split(B)):
                fn=layer if off==0 else layer.forward
                new=fn(t,**r.kw[j])
                t.copy_(new)
                del new
        states.extend([torch.cat(tmp),x[:,-1].clone()])
    # Use native bfloat16 rounding at every one of the fixed additions.
    # Upper blocks have no per-layer embedding writes. The attention and
    # MLP changes leave all query positions before E unchanged.
    stages=torch.stack(states)
    del states
    for a,k in enumerate(NAMES):
        coef=r.ref[k+'gate'][ids]
        raw=r.ref[k+'raw'][ids]
        add=(raw[:,None,:]*coef[:,:,None]).flatten(1)
        stages[:a+1].add_(add)
    control=(activation.bfloat16()==r.b['z'][ids]).all(1)
    assert torch.equal(stages[:,control],r.ref['final'][ids[control]][None].expand(len(stages),-1,-1))
    tokens=[]
    scores=[]
    for y in stages:
        x[:,-1]=y
        t,s=r.predict(x)
        tokens.append(t)
        scores.append(s)
    return torch.stack(tokens,1),torch.stack(scores,1)

def profile(r,index,proposals,progress=None):
    B=r.bs
    n=len(index)
    order=list(proposals)
    rows=np.tile(index,len(order))
    z=np.concatenate([y.astype(np.float32)for y in proposals.values()])
    def compute(a,b):
        source=torch.as_tensor(rows[a:b],device='cuda')
        q=torch.as_tensor(z[a:b],device='cuda')
        if len(q)%B:
            pad=B-len(q)%B
            source=torch.cat([source,source[:1].expand(pad)])
            q=torch.cat([q,q[:1].expand(pad,-1)])
        ids,scores=forward(r,source,q)
        return [ids[:b-a].tolist(),scores[:b-a].tolist()]
    parts=[]
    for a in range(0,len(rows),B*r.window):
        b=min(len(rows),a+B*r.window)
        call=lambda:compute(a,b)
        v=call()if progress is None else progress(a,call)
        parts.append(v)
        print('profile',a,b,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    result={'summary':summary(proposals)}
    for j,name in enumerate(('ids','scores')):
        value=np.concatenate([v[j]for v in parts])
        result[name]=dict(zip(order,value.reshape(len(order),n,*value.shape[1:]).tolist()))
    return result
