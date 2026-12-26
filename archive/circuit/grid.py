"""Balanced input grid and natural, recipient-specific changes to block 16."""
import itertools
import time
import numpy as np
import torch
from engine import Model,Batch,edit,ROOT,metadata,archive,ALL,PAIR,row_values,idx

DEV=(2,5,8)
DEMO={(23,4),(67,5)}
GRID=list(itertools.product(range(10,100),range(1,10)))
OFFSETS=tuple((i*3+1)%9+1 for i in range(9))
def other(n):
    return 10*((n//10+2)%9+1)+(n%10+5)%10
def cells(split):
    return [(n,b,d) for n,b in GRID if (n//10 in DEV)==(split=='dev')
            for d in range(1,10) if b!=d and (n,b) not in DEMO and (n,d) not in DEMO]
def chunks(seq,size=320):
    for i in range(0,len(seq),size):
        yield seq[i:i+size]
def input_values(model):
    # Independent prompts. Discard the equals position and all residuals.
    return torch.cat([row_values(model.bank(x)) for x in chunks(GRID,270)]).view(90,9,2,64)

def abspos(t):
    return [(n-10)*9+b-1 for n,b in t]

@torch.inference_mode()
def describe(model):
    fields={}
    def keep(name,x):
        fields.setdefault(name,[]).append(x.float().cpu().numpy())
    for chunk in chunks(GRID,270):
        b=Batch(model,chunk)
        # Supply the arithmetic prefix to measure reads at all three decimal
        # steps. Only the three-digit cases are used for the later steps.
        teacher=model.encode(chunk)[:,-3:].clone()
        teacher[:]=torch.tensor([[15+int(z) for z in str(n*j).ljust(3,'0')] for n,j in chunk],device='cuda')
        def observe(batch,weights,h,cache):
            i=batch.i
            keep('alpha'+str(i),weights)
            keep('h'+str(i),h[:,7:9])
            if i==0:
                keep('v',cache.values[:,1,batch.r])
                keep('k',cache.keys[:,1,batch.r])
            # Check that the explicit attention computation reconstructs
            # the selected native head outputs to bf16 tolerance.
            vv=cache.values[:,1:2].float()
            manual=weights[:,7:9,None,:]@vv
            error=(manual.squeeze(2)-h[:,7:9].float()).norm(dim=-1)/h[:,7:9].float().norm(dim=-1).clamp_min(1e-6)
            keep('err'+str(i),error)
        def recorder(batch,add):
            batch.value_edge(add,None,collect=observe)
        keep('forced',b.run(recorder,steps=3,teacher=teacher))
        keep('clean',b.run())
    fields={k:np.concatenate(v,axis=0) for k,v in fields.items()}
    fields['facts']=np.array(GRID)
    fields['prompt']=model.encode(GRID[:1]).cpu().numpy()
    fields['clean']=fields['clean'].astype(np.int32)
    print('max relative error',max(fields['err'+str(i)].max() for i in range(3)))
    np.savez_compressed(ROOT/'data'/'representations.npz',**fields)

def key_and_value(batch,new_k,new_v):
    """Reweight R, keeping the kernel softmax normalization over other keys.

    Recompute the per-head output via attention weights before and after the
    change, applying only their difference to the kernel output.
    """
    def configure(b,add):
        module=b.layers[16].self_attn
        saved={}
        def before(m,a,kw):
            saved['rope']=kw['position_embeddings']
        def query(m,a,h):
            from transformers.models.qwen2.modeling_qwen2 import rotate_half
            cos,sin=saved['rope']
            q=h.view(b.n,-1,14,64).transpose(1,2)
            saved['q']=(q*cos[:,None]+rotate_half(q)*sin[:,None])[:,7:9,-1:].float()
        def update(m,a):
            state=b.past.layers[16]
            k=state.keys[:,1:2].float()
            v=state.values[:,1:2].float()
            def output(k,v):
                return (((saved['q']@k.transpose(-1,-2))*module.scaling).softmax(-1)@v).squeeze(2)
            old=output(k,v)
            if new_k is not None:k[:,:,b.r]=new_k[:,1:2].float()
            if new_v is not None:v[:,:,b.r]=new_v[:,1:2].float()
            h=a[0].clone()
            head=h[:,-1].view(b.n,14,64)
            head[:,7:9]=(head[:,7:9].float()+output(k,v)-old).to(h.dtype)
            return (h,)
        add(module,before,pre=True,with_kwargs=True)
        add(module.q_proj,query)
        add(module.o_proj,update,pre=True)
    return configure

def equal_product(n,b):
    """All available other factorizations m*d=n*b in the two-digit grid."""
    return [(n*b//d,d) for d in range(2,10) if d!=b and n*b%d==0 and 10<=n*b//d<100 and (n*b//d,d) not in DEMO]

def read(bank,facts):
    f=torch.tensor(abspos(facts),device='cuda')
    return bank.view(-1,2,64).index_select(0,f)

def selected_values(v,source,base,mean):
    # Supply a different left operand, or remove its influence by averaging.
    diff=[(other(n),d) for n,d in source]
    same=[(other(n),b) for n,b in base]
    return dict(unrelated=read(v,diff),same_b=read(v,same),
                mean=mean[[d-1 for n,d in source]],equal=read(v,[(n*b//d,d) if n*b%d==0 and 10<=n*b//d<100 else (n,d)
                    for (n,b),(_,d) in zip(base,source)]))

def stream(model,pairs,v,mean,full=True):
    base=[(n,b) for n,b,d in pairs]
    source=[(n,d) for n,b,d in pairs]
    b=Batch(model,base)
    alt=Batch(model,source)
    results={}
    def test(key,fn=None):
        results[key]=b.run(fn).tolist()
    test('clean')
    results['target']=alt.run().tolist()
    v0=b.past.layers[16].values[:,:,b.r].clone()
    v1=alt.past.layers[16].values[:,:,b.r].clone()
    k1=alt.past.layers[16].keys[:,:,b.r].clone()
    del alt
    test('identity',edit(values=v0))
    assert results['identity']==results['clean']
    other_values=selected_values(v,source,base,mean)
    for name,heads in [('7',(7,)),('8',(8,)),('78',PAIR)]:
        test(name,edit(values=v1,heads=heads))
    for name in ['mean','unrelated','same_b']:
        test(name,edit(values=other_values[name]))
    if not full:return results
    test('key',key_and_value(b,k1,None))
    test('kv',key_and_value(b,k1,v1))
    for name,heads in [('7',(7,)),('78',PAIR)]:
        test(name+'_E',edit(values=v1,heads=heads,when='E'))
        test(name+'_later',edit(values=v1,heads=heads,when='later'))
    test('other',edit(values=v1,heads=tuple(h for h in ALL if h not in PAIR)))
    test('all',edit(values=v1,heads=ALL))
    test('same_7',edit(values=other_values['same_b'],heads=(7,)))
    test('unrelated_7',edit(values=other_values['unrelated'],heads=(7,)))
    test('mean_7',edit(values=other_values['mean'],heads=(7,)))
    # A second source with the same product when possible. Other rows are
    # ignored in this comparison and receive a standard same-left transplant.
    test('equal',edit(values=other_values['equal']))
    test('equal_7',edit(values=other_values['equal'],heads=(7,)))
    # Random label control is a fixed cyclic derangement of 2..9.
    wrong=mean[[1+(d-2+3)%8 for _,d in source]]
    test('wrong_label',edit(values=wrong))
    return results

def natural(model,split,v,mean,extra=False):
    ps=[(n,b,d) for n,b,d in cells(split) if ((n*b<100 or n*d<100)==extra)]
    out=dict(meta=metadata(),split=split,pairs=ps,arms={})
    name='short' if extra else 'natural'
    for j,c in enumerate(chunks(ps)):
        obs=stream(model,c,v,mean,not extra)
        for k,y in obs.items():out['arms'].setdefault(k,[]).extend(y)
        print(name,split,j,len(c),time.ctime(),flush=True)
    archive(ROOT/'data'/f'{name}_{split}.json.gz',out)

@torch.inference_mode()
def run():
    model=Model()
    describe(model)
    v=input_values(model)
    mean=v[[n-10 for n in range(10,100) if n//10 in DEV and n!=23]].float().mean(0)
    for split in ['dev','test']:natural(model,split,v,mean)
    for split in ['dev','test']:natural(model,split,v,mean,True)
if __name__=='__main__':run()
