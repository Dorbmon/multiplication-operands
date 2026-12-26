"""Run affected and reference branches on identical, freely generated tokens."""
import sys,time,hashlib
import numpy as np
import torch
from sparsity import (DATA,ROOT,WIDTH,BLOCKS,SEEDS,PROMPTS,TAGS,statistics,candidates,alternatives,
            batches,rows,select,load,digest)
sys.path[:0]=[str(ROOT.parent/'links'),str(ROOT.parent/'circuit'),str(ROOT.parent)]
from bounded import communication,LATE
from circuit_test import codebook,controlled
from engine import Model,Batch,PAIR,archive,metadata
from recent.batches import Resume

def masked(bits=None,side=None):
    def configure(b,add,n):
        if side is not None:
            m=b.layers[20].mlp
            # The name labels the input that remains responsive.
            held=m.gate_proj if side=='up' else m.up_proj
            add(held,lambda m,a,h:torch.cat([h[n:],h[n:]]))
        if bits is None:return
        for order,j in enumerate(BLOCKS):
            def select(m,a,i=order):
                h=a[0]
                source=h[n:]
                mixed=torch.where(bits[i],h[:n],source)
                return (torch.cat([mixed,source]),)
            add(b.layers[j].mlp.down_proj,select,pre=True)
    return configure

def settings(split,rank,selection):
    if split=='dev':return candidates(rank['integral'])
    return alternatives(rank,selection['winner'])

def compute(s,part,book,split,banks):
    n=len(part)
    base=[(n,b)for n,b,d in part]
    b=Batch(s,base+base)
    v=book[[d-1 for n,b,d in part]]
    connect=communication('all',step=1)
    def edit(mask=None,heads=PAIR,attention=True,side=None,steps=range(5)):
        return controlled(b,v,BLOCKS,heads=heads,attn={22:LATE} if attention else None,
              stop=connect if attention else None,stats=masked(mask,side),step_mask=steps)[:,:4].tolist()
    ans=dict(clean=b.run()[:n,:4].tolist(),full=edit(),null=edit(heads=()))
    assert ans['clean']==ans['null']
    for k,m in banks.items():ans[k]=edit(m)
    if split=='dev':
        assert ans['layer4864']==ans['global4864']==ans['full']
    else:
        per_layer=int(banks['selected'].sum().item()/len(BLOCKS))
        reference='level'+str(per_layer)if per_layer<WIDTH else 'full'
        assert ans['selected']==ans[reference]
        x=banks['selected']
        ans.update(unrestricted=controlled(b,v,None)[:,:4].tolist(),direct=edit(attention=False),
             no_e=edit(x,attention=False),h7=edit(x,heads=(7,)),h8=edit(x,heads=(8,)),
             gate=edit(x,side='gate'),up=edit(x,side='up'),prompt=edit(x,steps={0}),
             later=edit(x,steps={1,2,3,4}))
    del b
    # The other equation is used only for eligibility.
    alt=Batch(s,[(n,d)for n,b,d in part])
    ans['target']=alt.run()[:,:4].tolist()
    return ans

@torch.inference_mode()
def main(bs,phases):
    rank=load('rank')
    stats=statistics(rank['parts'])
    source=hashlib.sha256((DATA/'rank.json.gz').read_bytes()).hexdigest()
    s=Model()
    book=codebook(s)
    assert metadata()==rank['meta']
    for tag in phases:
        split='dev' if tag=='dev' else 'test'
        if tag=='alternate':
            del s
            s=Model(PROMPTS[1])
        assert s.prefix==PROMPTS[int(tag=='alternate')]
        if split=='test':
            dev=load('dev')
            selected=select(dev['ids'])
            assert selected==dev['selection']
        else:selected=None
        options=settings(split,stats,selected)
        ids={k:torch.as_tensor(x,device='cuda')for k,x in options.items()}
        hdr=dict(meta=metadata(),tag=tag,bs=bs,rows=rows(split),selection=selected,prefix=s.prefix)
        cache=Resume('sparse_free_'+tag,dict(hdr,rank=source,sha=digest()),[])
        out=dict(hdr,ids={})
        for i,c in batches(split,bs):
            q=cache(i,lambda:compute(s,c,book,split,ids))
            for k,y in q.items():out['ids'].setdefault(k,[]).extend(y)
            print(tag,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if split=='dev':
            out['selection']=select(out['ids'])
            print(out['selection']['winner'],flush=True)
        archive(DATA/(tag+'.json.gz'),out)
if __name__=='__main__':main(int(sys.argv[1]),sys.argv[2:])
