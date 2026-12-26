"""Reproduce the earlier prompt-only swap and isolate right-operand directions."""
import json
import time
import torch
from engine import Model, Batch, ROOT, PAIR, edit, archive, metadata
from grid import chunks
from paths import triple
from circuit_test import codebook

def legacy(model):
    old=json.loads((ROOT.parent/'extension/confirm.json').read_text())
    previous=json.loads((ROOT.parent/'extension/natural.json').read_text())
    pairs=[(n,b,d) for c in old['cases'] for n,b in [c['base']] for _,d in c['donors']]
    b=Batch(model,[(n,l) for n,l,r in pairs])
    alt=Batch(model,[(n,r) for n,l,r in pairs])
    cache={}
    def capture(batch,add):
        if batch.i==0:
            def get(m,a):cache['z']=a[0].clone()
            add(batch.layers[16].self_attn.o_proj,get,pre=True)
    out=dict(meta=metadata(),pairs=pairs,arms={'clean':b.run().tolist(),'target':alt.run(capture).tolist()})
    v=alt.past.layers[16].values[:,:,alt.r].clone()
    for a,k in [('clean','original'),('target','changed')]:
        assert out['arms'][a]==[r['ids'] for r in previous[k]]
    for name,heads,oldname in [('7',(7,),'7'),('8',(8,),'8'),('78',PAIR,'(7, 8)')]:
        def swap(batch,add):
            if batch.i:return
            def replace(m,a):
                z=a[0].clone().view(b.n,2,14,64)
                z[:,:,list(heads)]=cache['z'].view_as(z)[:,:,list(heads)]
                return (z.reshape_as(a[0]),)
            add(b.layers[16].self_attn.o_proj,replace,pre=True)
        def combine(batch,add):
            swap(batch,add)
            batch.value_edge(add,v,heads,when='later')
        y=b.run(swap).tolist()
        assert y==[r['ids'] for r in previous['swap']['forward_'+oldname]]
        out['arms']['whole_'+name]=y
        out['arms']['plus_later_'+name]=b.run(combine).tolist()
        for when in ['E','later','all']:
            out['arms']['value_'+name+'_'+when]=b.run(edit(values=v,heads=heads,when=when)).tolist()
    archive(ROOT/'data'/'legacy.json.gz',out)

def project(x,basis):
    return (x@basis)@basis.T

def scale(x,z):
    return x.norm(dim=-1,keepdim=True)*z/z.norm(dim=-1,keepdim=True).clamp_min(1e-10)

@torch.inference_mode()
def run():
    s=Model()
    legacy(s)
    v=codebook(s)
    book=v[:,1]
    centered=book-book.mean(0)
    u,sv,vt=torch.linalg.svd(centered.double(),full_matrices=False)
    pcs=vt.T.float()
    linear=centered.T@torch.arange(-4.,5.,device='cuda')
    basis=linear[:,None]/linear.norm()
    ps=triple('test')
    out=dict(meta=metadata(),pairs=ps,arms={},singular=sv.tolist(),codes=book.tolist(),directions=pcs[:,:8].tolist())
    random={}
    for seed in [17,29,53,71,103]:
        gen=torch.Generator().manual_seed(seed)
        random[seed]=torch.linalg.qr(torch.randn(64,8,generator=gen)).Q.cuda()
    for j,c in enumerate(chunks(ps)):
        n,g,d=torch.tensor(c,device='cuda').T
        b=Batch(s,[(n,g) for n,g,d in c])
        a=Batch(s,[(n,d) for n,g,d in c])
        def store(name,ids):out['arms'].setdefault(name,[]).extend(ids.tolist())
        store('clean',b.run())
        store('target',a.run())
        old=b.past.layers[16].values[:,:,b.r].float().clone()
        new=a.past.layers[16].values[:,:,a.r].float().clone()
        dv=new[:,1]-old[:,1]
        def test(name,delta):
            value=old.clone()
            value[:,1]+=delta
            store(name,b.run(edit(values=value)))
        test('full',dv)
        test('linear',project(dv,basis))
        test('linear_scaled',scale(dv,project(dv,basis)))
        test('minus_linear',dv-project(dv,basis))
        for k in range(1,9):
            z=project(dv,pcs[:,:k])
            test('rank'+str(k),z)
            test('rest'+str(k),dv-z)
        for seed,q in random.items():
            test('random'+str(seed),scale(dv,project(dv,q)))
        test('average_difference',book[d-1]-book[g-1])
        # Conflict between a correct direction and the other head carrying a
        # third digit e. e is different from both requested and native digits.
        e=(d-1)%8+2 # d+1 wrapping 9 to 2
        e=torch.where(e==g,(e-1)%8+2,e)
        assert torch.all((e!=g)&(e!=d)&(e>=2)&(e<=9))
        out.setdefault('third',[]).extend(e.tolist())
        for name,d7,d8 in [('agree',d,d),('d7',d,e),('d8',e,d),('agree_third',e,e)]:
            def split(batch,add):
                batch.value_edge(add,v[d7-1],(7,))
                batch.value_edge(add,v[d8-1],(8,))
            store(name,b.run(split))
        store('third',Batch(s,[(a0,e0) for (a0,_,_),e0 in zip(c,e.tolist())]).run())
        del a,b
        print(j,time.ctime(),flush=True)
    archive(ROOT/'data'/'directions.json.gz',out)
if __name__=='__main__':run()
