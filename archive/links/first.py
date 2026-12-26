"""The first MLP write, its direct skip, and the multiplier read in block 16."""
import sys,time,gzip,json
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'circuit')]
from engine import Model,Batch,edit,PAIR,ALL,archive,metadata,plus,hooks
from grid import chunks
from paths import triple
from graph import NEW
from early import FACTS

def sources(s):
    records={}
    with hooks()as add:
        def grab(m,a,h):records['isolated']=h[:,-1].clone()
        add(s.layers[0].mlp,grab)
        s.m.model(torch.arange(16,25,device='cuda')[:,None],use_cache=False)
    with hooks() as add:
        def mean(m,a,h):records['attention']=h[:,-2].float().mean(0).to(h.dtype)
        add(s.layers[0].self_attn.o_proj,mean)
        s.m.model(s.encode(FACTS),use_cache=False)
    return records

def compute(batch,mlp=None,att=None,read=None,heads=PAIR,keep=False):
    states={}
    def intervention(b,add):
        if b.i==0:
            assert b.suffix.size(1)==2
            block=b.layers[0]
            def change(key,h,z):
                if z is not None:
                    h=h.clone()
                    h[:,0]=z
                if keep:states[key]=h[:,0].clone()
                return h
            add(block.self_attn.o_proj,lambda m,a,h:change('att',h,att))
            add(block.mlp,lambda m,a,h:change('mlp',h,mlp))
            if keep:
                def stream(m,a):states['pre']=a[0][:,0].clone()
                add(b.layers[16].input_layernorm,stream,pre=True)
        if read is not None:b.value_edge(add,read,heads)
    y=batch.run(intervention)
    if keep:
        states['v']=batch.past.layers[16].values[:,:,batch.r].clone()
        return y,states
    return y

def variants(s,rows,aux):
    base=Batch(s,[(n,b)for n,b,d in rows])
    other=Batch(s,[(n,d)for n,b,d in rows])
    normal,B=compute(base,keep=True)
    target,J=compute(other,keep=True)
    ids=dict(clean=normal,target=target)
    ids['restore']=compute(other,B['mlp'])
    del other
    t,J0=compute(base,J['mlp'],keep=True)
    ids['M0']=t
    ids['A0']=compute(base,att=J['att'])
    ids['sham']=compute(base,B['mlp'],B['att'],B['v'])
    assert torch.equal(normal,ids['sham'])
    lv=s.layers[16]
    def project(y):return lv.self_attn.v_proj(lv.input_layernorm(y)).reshape(-1,2,64)
    def gather(tag,h):
        ids[tag]=base.run(edit(values=h))
    gather('native_pair',J['v'])
    gather('read',J0['v'])
    gather('direct',project(plus(B['pre'],J['mlp'].float()-B['mlp'].float())))
    gather('indirect',project(plus(J0['pre'],B['mlp'].float()-J['mlp'].float())))
    for k,v in [('stop7',(7,)),('stop8',(8,)),('stop_both',PAIR),('stop_all',ALL)]:
        ids[k]=compute(base,J['mlp'],read=B['v'],heads=v)
    ids['direct_check']=base.run(edit(values=project(B['pre'])))
    ids['read7']=base.run(edit(values=J0['v'],heads=(7,)))
    n,b,d=torch.tensor(rows,device='cuda').T
    l=s.layers[0]
    def E(u):return s.m.model.embed_tokens(u+15)
    def M(x):return l.mlp(l.post_attention_layernorm(x))
    codes={'digit':M(E(d)+B['att']),'context':M(E(b)+J['att']),
           'isolated':aux['isolated'][d-1],'plain':M(E(d)),'average':M(E(d)+aux['attention']),
           'replay':M(E(b)+B['att'])}
    for label,c in codes.items():ids[label]=compute(base,c)
    controls={}
    def difference(x,y):return (x.float()-y.float()).square().sum(-1)
    for key in ['mlp','att','pre','v']:
        def get(o):
            a=o[key]
            return a[:,1]if key=='v'else a
        z1,z2,z3=map(get,[B,J,J0])
        controls[key]=[difference(z1,z2).tolist(),difference(z2,z3).tolist()]
    for k,x in codes.items():controls['input_'+k]=difference(x,J['mlp']).tolist()
    controls['value_check']=difference(project(B['pre'])[:,1],B['v'][:,1]).tolist()
    return ids,controls

@torch.inference_mode()
def run(tag):
    s=Model()
    info=metadata()
    if tag=='fp32':
        s.m.float()
        info.update(dtype='torch.float32',attention='math',tf32=False)
    aux=sources(s)
    if tag=='new':
        del s
        s=Model(NEW)
    else:assert tag in ('original','fp32')
    rows=triple('test')
    bs=200 if tag=='fp32'else 320
    o=dict(meta=info,prefix=s.prefix,pairs=rows,bs=bs,ids={},errors=[])
    if tag=='fp32':
        r=json.load(gzip.open(ROOT.parent/'circuit/data/precision.json.gz'))['arms']
        ref=dict(ids={'target':r['target'],'clean':r['single_clean'],'pair':r['single_edit']})
    else:ref=json.load(gzip.open(ROOT/'data/gain.json.gz'))['test'if tag=='original'else'new']
    for j,c in enumerate(chunks(rows,bs)):
        ids,diag=variants(s,c,aux)
        for k,t in ids.items():o['ids'].setdefault(k,[]).extend(t.tolist())
        o['errors'].append(diag)
        for x,y in [('clean','clean'),('target','target'),('native_pair','pair')]:
            assert ids[x].tolist()==ref['ids'][y][bs*j:bs*j+len(c)]
        print(tag,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(ROOT/'data'/('first_'+tag+'.json.gz'),o)
if __name__=='__main__':
    from torch.nn.attention import SDPBackend,sdpa_kernel
    for tag in sys.argv[1:]:
        if tag=='fp32':
            torch.set_float32_matmul_precision('highest')
            assert not torch.backends.cuda.matmul.allow_tf32
            with sdpa_kernel(SDPBackend.MATH):run(tag)
        else:run(tag)
