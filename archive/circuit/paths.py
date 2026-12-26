"""Path-specific interventions using synchronized counterfactual histories."""
from time import ctime
import torch
from engine import Model, Batch, PAIR, edit, plus, archive, ROOT, metadata
from grid import chunks,cells

def triple(split):
    return [(n,b,d) for n,b,d in cells(split) if n*b>=100 and n*d>=100]

def dual(b,v,mode,receivers=(20,),heads=PAIR,collect=None,steps=5):
    """First half supplies the final answer. Reference half uses the same IDs.

    A branch with changed reads gets v at R for the addressed heads. R's own
    query is never intervened upon. Only the norm input to each designated
    MLP is changed, so the original residual skip always stays in its world.
    """
    assert b.n==len(v)*2
    n=len(v)
    controlled=mode in ('block','subtract','only_other','edited')
    def source(batch,original):
        return torch.cat([v,original[n:]]) if controlled else torch.cat([original[:n],v])
    def configure(batch,add):
        batch.value_edge(add,source,heads)
        data={}
        if mode in ('direct','subtract','only_other'):
            def get_change(m,a,h):
                data['diff']=h[:n].float()-h[n:].float()
            add(batch.layers[16].self_attn.o_proj,get_change)
        def reroute(m,a):
            t=a[0]
            if mode in ('block','only'):
                replacement=t[n:]
            elif mode in ('direct','subtract'):
                replacement=plus(t[:n],-data['diff'])
            elif mode=='only_other':
                replacement=plus(t[n:],data['diff'])
            elif mode=='bypass':
                return
            else:raise ValueError(mode)
            return (torch.cat([replacement,t[n:]]),)
        if mode not in ('edited','clean'):
            for i in receivers:
                add(batch.layers[i].post_attention_layernorm,reroute,pre=True)
        if collect is not None:collect(batch,add,n)
    b.past.crop(b.r)
    b.aux={}
    x=b.suffix
    ids=[]
    for i in range(steps):
        b.i=i
        scores=b.step(x,configure)
        token=scores[:n].argmax(-1)
        ids.append(token)
        x=token.repeat(2).unsqueeze(1)
    return torch.stack(ids,1)

def references(model,c):
    source=[(n,d) for n,_,d in c]
    alt=Batch(model,source)
    target=alt.run()
    v=alt.past.layers[16].values[:,:,alt.r].clone()
    del alt
    base=[(n,b) for n,b,_ in c]
    return target,v,Batch(model,base+base)

def experiments(b,v):
    yield 'clean',dual(b,v,'clean')
    yield 'edited',dual(b,v,'edited')
    for mode in ('block','only','direct','subtract','only_other'):
        yield mode,dual(b,v,mode)
    for h in [7,8]:
        for mode in ['edited','block','only']:
            yield f'{mode}_h{h}',dual(b,v,mode,heads=(h,))
    for l in [16,17,18,19,21,22,23]:
        yield 'block_'+str(l),dual(b,v,'block',(l,))
        yield 'only_'+str(l),dual(b,v,'only',(l,))
    for k,s in [('16_19',range(16,20)),('16_20',range(16,21)),('18_20',range(18,21)),('16_21',range(16,22)),('18_21',range(18,22))]:
        yield 'block_'+k,dual(b,v,'block',s)
        yield 'only_'+k,dual(b,v,'only',s)

@torch.inference_mode()
def run(split):
    model=Model()
    cases=triple(split)
    out=dict(meta=metadata(),split=split,pairs=cases,arms={})
    for j,c in enumerate(chunks(cases,240)):
        target,v,b=references(model,c)
        def store(k,ids):
            out['arms'].setdefault(k,[]).extend(ids.tolist())
        store('target',target)
        for key,ids in experiments(b,v):
            store(key,ids)
        print(split,j,len(c),ctime(),flush=True)
        del b
        archive(ROOT/'data'/f'paths_{split}.json.gz',out)

if __name__=='__main__':
    import sys
    run(sys.argv[1])
