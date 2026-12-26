"""Layer controls, cache rescue using same-left donors and an independent SDPA check."""
import time
import torch
from torch.nn.functional import scaled_dot_product_attention
from engine import Model,Batch,PAIR,ALL,edit,archive,ROOT,metadata,rotate_half
from grid import chunks
from paths import triple

def sdpa_replacement(v,heads=PAIR):
    """Recompute attention on the final query with V_R swapped before SDPA.

    This validation does not add a weighted difference to the native output.
    It makes local copies of K,V, with the group-shared tensors expanded.
    """
    def configure(batch,add):
        att=batch.layers[16].self_attn
        box={}
        def before(m,a,kw):
            box['rope']=kw['position_embeddings']
        def query(m,a,h):
            cos,sin=box['rope']
            x=h.view(batch.n,-1,14,64).transpose(1,2)
            box['q']=(x*cos[:,None]+rotate_half(x)*sin[:,None])[:,:,-1:]
        def update(m,a):
            kv=batch.past.layers[16]
            k=kv.keys.index_select(1,batch.group)
            vals=kv.values.index_select(1,batch.group)
            vals[:,list(heads),batch.r]=v.index_select(1,batch.group)[:,list(heads)]
            o=scaled_dot_product_attention(box['q'],k,vals,scale=att.scaling)
            h=a[0].clone()
            rows=h[:,-1].view(batch.n,14,64)
            rows[:,list(heads)]=o[:,list(heads),0]
            return (h,)
        add(att,before,pre=True,with_kwargs=True)
        add(att.q_proj,query)
        add(att.o_proj,update,pre=True)
    return configure

def whole_suffix(site,state,v=None,heads=PAIR):
    def configure(batch,add):
        if batch.i==0:
            add(batch.layers[site],lambda m,a,h:state)
        elif v is not None:
            batch.value_edge(add,v,heads)
    return configure

@torch.inference_mode()
def run():
    s=Model()
    ps=triple('test')
    out=dict(meta=metadata(),pairs=ps,arms={})
    for j,c in enumerate(chunks(ps)):
        b=Batch(s,[(n,b) for n,b,d in c])
        a=Batch(s,[(n,d) for n,b,d in c])
        suffix={}
        def capture(batch,add):
            if batch.i==0:
                def store(i,h):suffix[i]=h.clone()
                for i in [15,16]:
                    add(batch.layers[i],lambda m,a,h,i=i:store(i,h))
        def record(k,y):out['arms'].setdefault(k,[]).extend(y.tolist())
        record('clean',b.run())
        record('target',a.run(capture))
        original=b.past.layers[16].values[:,:,b.r].clone()
        vs=[kv.values[:,:,b.r].clone() for kv in a.past.layers]
        del a
        for i,v in enumerate(vs):
            record('v'+str(i),b.run(lambda batch,add:batch.value_edge(add,v,ALL,layer=i)))
        v=vs[16]
        for k,h in [('7',(7,)),('78',PAIR)]:
            record('kernel'+k,b.run(sdpa_replacement(v,h)))
        record('kernel_sham',b.run(sdpa_replacement(original)))
        for i in [15,16]:record('post'+str(i),b.run(whole_suffix(i,suffix[i])))
        for k,h in [('7',(7,)),('8',(8,)),('78',PAIR),('all',ALL)]:
            record('post16_later'+k,b.run(whole_suffix(16,suffix[16],v,h)))
        print(j,time.ctime(),flush=True)
        del b
    archive(ROOT/'data'/'specificity.json.gz',out)
if __name__=='__main__':run()
