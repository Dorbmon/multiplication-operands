"""Constrain MLP writes using the fixed, normalized digit-readout contrasts."""
import torch
import time
from engine import ROOT,Model,archive,metadata,plus,Batch
from channels import unembed
from grid import chunks
from paths import references,triple,dual
from units import independent,command,cases

def spaces(s):
    u=unembed(s).double()
    q=torch.linalg.qr((u[1:]-u[:1]).T).Q.float()
    assert q.shape==(896,9)
    assert (q@(q.T@u.float().T)-u.float().T).norm()/u.norm()<1e-5
    out={'digit':q}
    for seed in [17,29,53]:
        gen=torch.Generator().manual_seed(seed)
        out[str(seed)]=torch.linalg.qr(torch.randn(896,9,generator=gen)).Q.cuda()
    return out

def project(x,q):
    return (x@q)@q.T
def scale(x,ref):
    return x*ref.norm(dim=-1,keepdim=True)/x.norm(dim=-1,keepdim=True).clamp_min(1e-8)

def filter_write(b,v,i,mode,q,control=None):
    """Compare how much of the response is due to logit-facing directions."""
    def collect(batch,add,n):
        box={}
        def change(m,a,h):
            alt,ref=h.float().chunk(2)
            delta=alt-ref
            part=project(delta,q)
            if control is not None:
                rand=project(delta,control)
                part=scale(rand,part) if mode.endswith('scaled') else rand
            if mode.startswith('keep'):new=ref+part
            elif mode.startswith('drop'):new=alt-part
            elif mode.startswith('bypass'):
                box['after']=part if mode=='bypass_part' else delta
                new=ref
            elif mode.startswith('subtract'):
                box['after']=-part if mode=='subtract_part' else -delta
                new=alt
            else:raise ValueError(mode)
            return torch.cat([new.to(h.dtype),h[n:]])
        add(batch.layers[i].mlp,change)
        if mode.startswith(('bypass','subtract')):
            def final(m,a,h):
                return torch.cat([plus(h[:n],box['after']),h[n:]])
            add(batch.layers[23],final)
    return dual(b,v,'edited',collect=collect)

def run_grid(s,q):
    ps=triple('test')
    out=dict(meta=metadata(),pairs=ps,arms={})
    for j,c in enumerate(chunks(ps,240)):
        target,v,b=references(s,c)
        def store(key,y):out['arms'].setdefault(key,[]).extend(y.tolist())
        store('target',target)
        for k in ['clean','edited','block']:store(k,dual(b,v,k))
        for i in range(16,24):
            for mode in ['keep','drop']:
                store(mode+str(i),filter_write(b,v,i,mode,q['digit']))
        for mode in ['bypass_part','bypass_all','subtract_part','subtract_all']:
            store(mode,filter_write(b,v,20,mode,q['digit']))
        for label in ['17','29','53']:
            for mode in ['keep','keep_scaled','drop_scaled']:
                store(mode+'_'+label,filter_write(b,v,20,mode,q['digit'],q[label]))
        del b
        print('readout',j,time.ctime())
    archive(ROOT/'data'/'readout.json.gz',out)

def run_units(s,q):
    u,r=independent(s)
    ps=cases()
    out=dict(meta=metadata(),pairs=ps,clean=[],first={},rms=[],margins=[])
    U=unembed(s)
    for j,c in enumerate(chunks(ps,400)):
        n,g,x,d=torch.tensor(c,device='cuda').T
        base=Batch(s,[(n,g) for n,g,x,d in c])
        y=base.run()
        out['clean'].extend(y.tolist())
        base.i=2
        unit=u[x]
        right=r[x%5,d-1]
        original={}
        def run(key,fn,write=None):
            def act(batch,add):
                if fn is not None:fn(batch,add)
                def capture(m,a,h):
                    if write is None:
                        original[key]=h[:,-1].float()
                        return
                    return write.to(h.dtype)[:,None,:]
                add(batch.layers[20].mlp,capture)
            base.past.crop(base.r+3)
            scores=base.step(y[:,1:2],act)
            out['first'].setdefault(key,[]).extend(scores.argmax(-1).tolist())
        edit=command(unit,right)
        run('base',None)
        run('both',edit)
        run('left',command(unit,right,right=()))
        run('right',command(unit,right,heads=()))
        clean=original['base']
        full=original['both']
        add=original['left']+original['right']-clean
        delta=full-add
        part=project(delta,q['digit'])
        out['rms'].extend(torch.stack([t.norm(dim=-1) for t in [full-clean,add-clean,delta,part]],1).tolist())
        target=U[x*d%10]-(U[n*g%10]+U[x*g%10]+U[n*d%10])/3
        out['margins'].extend(torch.stack([(proposal*target).sum(-1) for proposal in [clean,add,full,delta]],1).tolist())
        run('add',edit,add)
        run('add_norm',edit,scale(add,full))
        run('add_change_norm',edit,clean+scale(add-clean,full-clean))
        run('remove_digit',edit,full-part)
        run('keep_digit',edit,add+part)
        run('minus',edit,add-delta)
        for seed in ['17','29','53']:
            wrong=project(delta,q[seed])
            run('keep_random'+seed,edit,add+scale(wrong,part))
            run('remove_random'+seed,edit,full-scale(wrong,part))
            run('noise'+seed,edit,full-scale(wrong,delta))
        print('units',j,time.ctime())
    archive(ROOT/'data'/'units_readout.json.gz',out)

@torch.inference_mode()
def main():
    s=Model()
    q=spaces(s)
    run_grid(s,q)
    run_units(s,q)
if __name__=='__main__':main()
