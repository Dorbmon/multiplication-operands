"""Development-selected attention paths and controls for head direction vs scale."""
import time
import torch
from engine import Model, PAIR, ROOT, metadata, archive
from grid import chunks
from circuit_test import codebook, controlled, ALL_M
from paths import triple, references

def norm_control(head):
    """Apply the H7 or H8 change alone, matched to the projected joint norm.

    This control uses pre-rounding output differences after the corresponding
    columns of W_O. The content of the omitted head is never added.
    """
    def modify(b,add,source,heads):
        weight=b.layers[16].self_attn.o_proj.weight[:,7*64:9*64].float()
        def hook(batch,weights,h,cache):
            v=cache.values[:,:,b.r]
            dv=(source(b,v).float()-v.float())[:,1]
            term=weights[:,7:9,b.r,None]*dv[:,None]
            both=term.flatten(1)@weight.T
            j=head-7
            one=term[:,j]@weight[:,64*j:64*(j+1)].T
            scale=both.norm(dim=-1)/one.norm(dim=-1).clamp_min(1e-9)
            batch.aux['write']=term[:,j]*scale[:,None]
        b.value_edge(add,None,collect=hook)
        def replace(m,a):
            out=a[0].clone()
            sl=slice(64*head,64*(head+1))
            out[:,-1,sl]=out[:,-1,sl].float()+b.aux['write']
            return (out,)
        add(b.layers[16].self_attn.o_proj,replace,pre=True)
    return modify

def conditions(b,v):
    for name,a in [('all22',None),('head4',[4]),('head046',[0,4,6]),('head789',[7,8,9])]:
        yield name,controlled(b,v,ALL_M,attn={22:a})
    yield 'with046_except20',controlled(b,v,tuple(i for i in ALL_M if i!=20),attn={22:[0,4,6]})
    for head in [7,8]:
        yield f'norm{head}',controlled(b,v,None,manip=norm_control(head))
    # Apply the two value changes only on the query that predicts a specific digit.
    for step in range(3):
        yield f'only{step}',controlled(b,v,None,step_mask=[step])
        yield f'skip{step}',controlled(b,v,None,step_mask=[i for i in range(5) if i!=step])

@torch.inference_mode()
def run():
    s=Model()
    mean=codebook(s)
    cases=triple('test')
    out=dict(meta=metadata(),pairs=cases,arms={})
    for j,c in enumerate(chunks(cases,240)):
        target,_,b=references(s,c)
        v=mean[[d-1 for _,_,d in c]]
        def store(k,ids):
            out['arms'].setdefault(k,[]).extend(ids.tolist())
        store('target',target)
        store('clean',b.run()[:len(c)])
        for name,y in conditions(b,v):store(name,y)
        del b
        print(j,time.ctime(),flush=True)
    archive(ROOT/'data'/'refinement.json.gz',out)

if __name__=='__main__':run()
