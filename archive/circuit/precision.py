"""Higher-precision robustness check of the transfer mechanism."""
import time, gzip, json
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel
from engine import ROOT, Model, Batch, edit, metadata, archive, PAIR, ALL, diff
from boundary import get_panel, start
from grid import chunks
from paths import triple, references, dual
from circuit_test import controlled, codebook, ALL_M
from channels import swap
from specificity import whole_suffix

def panel(s,meta):
    cs,b,donor,local=get_panel(s)
    delta=diff(donor,local)
    clean,v0=start(b)
    early,v1=start(b,delta['15'])
    out=dict(meta=meta,cases=cs,arms={'clean':clean.tolist(),'15':early.tolist()})
    for k in ['A','16']:
        out['arms'][k]=b.run(edit(k,delta[k])).tolist()
        out['arms']['delay'+k]=b.run(edit(k,delta['15'])).tolist()
        out['arms']['recover'+k]=b.run(edit(k,delta['15'],v1)).tolist()
    for name,hs in [('7',(7,)),('8',(8,)),('78',PAIR)]:
        out['arms']['restore'+name]=b.run(edit('15',delta['15'],v0,hs)).tolist()
    archive(ROOT/'data'/'boundary_fp32.json.gz',out)

def natural(s,meta):
    mean=codebook(s)
    ps=triple('test')
    out=dict(meta=meta,pairs=ps,arms={})
    groups=json.load(gzip.open(ROOT/'data'/'ranking.json.gz'))['groups']
    for j,c in enumerate(chunks(ps,200)):
        def store(k,y):out['arms'].setdefault(k,[]).extend(y.tolist())
        target,v,b=references(s,c)
        m=mean[[d-1 for n,g,d in c]]
        store('target',target)
        store('clean',dual(b,v,'clean'))
        for key,heads in [('7',(7,)),('8',(8,)),('78',PAIR),('other',tuple(i for i in ALL if i not in PAIR))]:
            store(key,dual(b,v,'edited',heads=heads))
        for key in ['block','only','direct','subtract']:
            store(key,dual(b,v,key))
        store('book',dual(b,m,'edited'))
        store('only20',controlled(b,m,(20,)))
        store('mlp',controlled(b,m,ALL_M))
        for k in ['block','keep']:store('top_'+k,swap(b,v,groups['top'],k))
        del b
        b=Batch(s,[(n,g) for n,g,d in c])
        a=Batch(s,[(n,d) for n,g,d in c])
        native={}
        def capture(batch,add):
            def save(h):native['16']=h.clone()
            if batch.i==0:add(batch.layers[16],lambda m,a,h:save(h))
        assert torch.equal(a.run(capture),target)
        store('single_clean',b.run())
        store('single_edit',b.run(edit(values=v)))
        store('post16',b.run(whole_suffix(16,native['16'])))
        store('post16_later78',b.run(whole_suffix(16,native['16'],v)))
        del b,a
        print(j,time.ctime())
    archive(ROOT/'data'/'precision.json.gz',out)

@torch.inference_mode()
def run():
    torch.set_float32_matmul_precision('highest')
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=metadata()
    meta.update(dtype='torch.float32',attention='math',tf32=False)
    with sdpa_kernel(SDPBackend.MATH):
        panel(s,meta)
        natural(s,meta)
if __name__=='__main__':run()
