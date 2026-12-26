"""Disentangle the preceding hidden state from the generated digit itself."""
import sys,time
import torch
from engine import Model,DEFAULT,ROOT,metadata,archive,PAIR,ALL,plus
from graph import NEW
from paths import references,triple
from grid import chunks
from circuit_test import controlled,codebook,ALL_M

LATE=(0,4,6)

def lag_only(lag,heads=LATE,times=(1,2,3,4)):
    # Both branches use exactly the same tokens. In the edited half, pass only
    # the change in the preceding V through the CLEAN attention weights.
    def intervention(b,add,n):
        if b.i<lag or b.i not in times:
            def hold(m,a,h):return torch.cat([h[n:],h[n:]])
            add(b.layers[22].self_attn.o_proj,hold)
            return
        def collect(batch,weights,h,cache):
            pos=b.r+1+b.i-lag
            v=cache.values[:,:,pos].float()
            delta=(v[:n]-v[n:]).index_select(1,b.group)
            batch.aux['z']=delta*weights[n:,:,pos,None]
        b.value_edge(add,None,layer=22,collect=collect)
        def recalc(m,a):
            h=a[0]
            z=h[n:].clone()
            rows=z[:,-1].view(n,14,64)
            ix=list(heads)
            rows[:,ix]=plus(rows[:,ix],b.aux['z'][:,ix])
            return (torch.cat([z,h[n:]]),)
        add(b.layers[22].self_attn.o_proj,recalc,pre=True)
    return intervention

def restore_prev(b,add,n,times,heads):
    if b.i not in times:return
    def original(batch,v):return torch.cat([v[n:],v[n:]])
    b.value_edge(add,original,heads,layer=22,offset=b.i)

def isolate_m20(base,v,which,heads=LATE,reverse=False):
    """Triplets Y, X, C. Y uses only X's previous value at the selected reads.

    Y and X both get H7/8 changed, but X has M20 clamped to C. Reverse runs
    X with only M20's output taken from the treated Y. At the first affected
    query this corresponds to a single path change with a shared prefix.
    """
    n=len(v)
    b=base
    def configure(batch,add):
        def source(_,p):
            return torch.cat([v,p[n:]]) if reverse else torch.cat([v,v,p[2*n:]])
        batch.value_edge(add,source)
        def restore(m,a,h):
            return torch.cat([h[:n],h[:n] if reverse else h[2*n:],h[2*n:]])
        add(batch.layers[20].mlp,restore)
        if batch.i in which:
            def receive(_,p):return torch.cat([p[n:2*n],p[n:]])
            batch.value_edge(add,receive,heads,layer=22,offset=b.i)
    b.past.crop(b.r)
    x=b.suffix
    tokens=[]
    for i in range(5):
        b.i=i
        t=b.step(x,configure)[:n].argmax(-1)
        tokens.append(t)
        x=t.repeat(3).unsqueeze(1)
    return torch.stack(tokens,1)

def arms(b,v):
    yield 'clean',b.run()[:len(v)]
    yield 'full',controlled(b,v,None)
    yield 'stack',controlled(b,v,ALL_M)
    for name,stop in [('lag1',lag_only(1)),('lag2',lag_only(2)),('lag1all',lag_only(1,ALL)),
                      ('lag1_tens',lag_only(1,times=[1])),('lag1_units',lag_only(1,times=[2]))]:
        yield name,controlled(b,v,ALL_M,attn={22:None},stop=stop)
    for name,when in [('tens',[1]),('units',[2]),('both',[1,2])]:
        yield 'restore_'+name,controlled(b,v,None,stop=lambda b,a,n:restore_prev(b,a,n,when,LATE))

@torch.inference_mode()
def run(label):
    s=Model()
    mean=codebook(s)
    if label=='new':
        del s
        s=Model(NEW)
    ps=triple('test')
    out=dict(meta=metadata(),prefix=s.prefix,pairs=ps,arms={})
    for j,c in enumerate(chunks(ps,240)):
        target,_,b=references(s,c)
        v=mean[[d-1 for _,_,d in c]]
        def store(k,ids):out['arms'].setdefault(k,[]).extend(ids.tolist())
        store('target',target)
        for name,y in arms(b,v):store(name,y)
        del b
        if label=='test':
            from engine import Batch
            trip=Batch(s,[(n,b0) for n,b0,d in c]*3)
            for k,which in [('full',[]),('tens',[1]),('units',[2])]:
                store('trip_'+k,isolate_m20(trip,v,which))
                if which:store('trip_reverse_'+k,isolate_m20(trip,v,which,reverse=True))
            del trip
        print(label,j,time.ctime())
    archive(ROOT/'data'/f'temporal_{label}.json.gz',out)

if __name__=='__main__':run(sys.argv[1])
