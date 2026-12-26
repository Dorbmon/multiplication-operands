"""A constrained replay of the branch initiated by the two value reads.

All downstream attention modules and every unlisted MLP write their output
from an unedited computation on the same token history. A retained MLP is
recomputed on the restricted residual. No manipulated activations are taken
from a full edit in this test.
"""
import time
import sys
import torch
from engine import Model,PAIR,archive,ROOT,metadata
from grid import chunks,DEV,input_values
from paths import references,triple

ALL_M=tuple(range(16,24))
CHAIN=(16,17,18,19,20,21)
def controlled(b,v,mlps,heads=PAIR,stop=None,step_mask=range(5),manip=None,stats=None,attn=None):
    n=len(v)
    assert b.n==2*n
    def copy(m,a,h):
        return torch.cat([h[n:],h[n:]])
    def intervention(batch,add):
        if batch.i in step_mask:
            def source(batch,original):
                return torch.cat([v,original[n:]])
            if manip is None:batch.value_edge(add,source,heads)
            else:manip(batch,add,source,heads)
        if mlps is not None:
            for i in ALL_M:
                if i>16:
                    if not attn or i not in attn:
                        add(batch.layers[i].self_attn.o_proj,copy)
                    elif attn[i] is not None:
                        def gate(m,a,act=attn[i]):
                            x=a[0].view(2,n,-1,14,64)
                            r=x[1].clone()
                            r[:,:,list(act)]=x[0,:,:,list(act)]
                            return (torch.cat([r,x[1]],0).reshape_as(a[0]),)
                        add(batch.layers[i].self_attn.o_proj,gate,pre=True)
                if i not in mlps:add(batch.layers[i].mlp,copy)
        if stop is not None:stop(batch,add,n)
        if stats is not None:stats(batch,add,n)
    b.past.crop(b.r)
    b.aux={}
    x=b.suffix
    tokens=[]
    for i in range(5):
        b.i=i
        scores=b.step(x,intervention)
        token=scores[:n].argmax(-1)
        tokens.append(token)
        x=token.repeat(2).unsqueeze(1)
    return torch.stack(tokens,1)

def codebook(model):
    # Only the development tens, omitting the demonstration multiplicand 23.
    v=input_values(model)
    return v[[n-10 for n in range(10,100) if n//10 in DEV and n!=23]].float().mean(0)
def tests(b,mean,labels):
    v=mean[[d-1 for n,_,d in labels]]
    for k,s in [('full',None),('no_mlp',()),('20',(20,)),('16_20',(16,20)),
               ('16_19',range(16,20)),('16_20_all',range(16,21)),
               ('16_21',CHAIN),('16_22',range(16,23)),('16_23',ALL_M)]:
        yield k,controlled(b,v,s)
    for i in ALL_M:
        yield 'except_'+str(i),controlled(b,v,[j for j in ALL_M if j!=i])
    for h in [7,8]:
        yield 'solo_'+str(h),controlled(b,v,ALL_M,(h,))

@torch.inference_mode()
def run(split):
    model=Model()
    mean=codebook(model)
    cases=triple(split)
    out=dict(meta=metadata(),split=split,pairs=cases,arms={})
    for j,c in enumerate(chunks(cases,240)):
        target,v,b=references(model,c)
        def store(k,ids):
            out['arms'].setdefault(k,[]).extend(ids.tolist())
        store('target',target)
        store('clean',b.run()[:len(c)])
        for name,y in tests(b,mean,c):store(name,y)
        del b
        archive(ROOT/'data'/f'circuit_{split}.json.gz',out)
        print(split,j,time.ctime(),flush=True)

if __name__=='__main__':run(sys.argv[1])
