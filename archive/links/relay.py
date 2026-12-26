"""Connect the prompt computation at E to the two later digit queries."""
import gzip,json,sys,time
from pathlib import Path
import torch
ROOT=Path(__file__).resolve().parent
sys.path[:0]=[str(ROOT.parent/'circuit'),str(ROOT.parent)]
from engine import Model,Batch,archive,metadata,PAIR,ALL,rotate_half
from grid import chunks
from circuit_test import codebook
from recent.panel import continuations

READ=(4,6,0)
MLPS=tuple(range(16,22))

class State:
    def __init__(self,s,ps,code,edges):
        self.s=s
        self.n=n=len(ps)
        self.edges=edges
        self.source=Batch(s,[(a,b) for a,b,d in ps])
        self.goal=Batch(s,[(a,d) for a,b,d in ps])
        self.code=code[[d-1 for a,b,d in ps]]
        self.clean,self.b=self.observe(self.source)
        self.target,self.d=self.observe(self.goal)
        x=s.layers[22]
        p=torch.tensor([[self.source.r+1]],device='cuda')
        self.cos,self.sin=s.m.model.rotary_emb(self.b['E22'],p)
        self.cos=self.cos[:,0,None]
        self.sin=self.sin[:,0,None]
        for world in [self.b,self.d]:
            v,k=self.project(world['E22'])
            for actual,ref in [(v,world['v22']),(k,world['k22'])]:
                assert ((actual.float()-ref.float()).norm()/ref.float().norm())<.005
    def observe(self,b):
        state={}
        def config(batch,add):
            if batch.i!=0:return
            def take(key,v):state[key]=v[:,-1].clone()
            def attention(batch,weights,h,c):
                state['alpha']=weights[:,list(PAIR),batch.r].clone()
            batch.value_edge(add,None,collect=attention)
            for i in MLPS:
                layer=batch.layers[i]
                add(layer.post_attention_layernorm,lambda m,a,i=i:take(i,a[0]),pre=True)
                add(layer.mlp,lambda m,a,h,i=i:take('y'+str(i),h))
            add(batch.layers[22],lambda m,a:take('E22',a[0]),pre=True)
        clean=b.run(config,steps=4)
        for i,t in [(16,b.r),(22,b.r+1)]:
            p=b.past.layers[i]
            state['k'+str(i)]=p.keys[:,:,t].clone()
            state['v'+str(i)]=p.values[:,:,t].clone()
        return clean,state
    def project(self,x):
        l=self.s.layers[22]
        z=l.input_layernorm(x.bfloat16())
        k=l.self_attn.k_proj(z).view(-1,2,64)
        k=k*self.cos+rotate_half(k)*self.sin
        return l.self_attn.v_proj(z).view(-1,2,64),k
    def estimate(self,mode='graph',drop=None):
        b=self.b
        z=self.code[:,1]-b['v16'][:,1].float()
        delta={}
        for h in PAIR:
            if h==drop:continue
            proj=self.s.layers[16].self_attn.o_proj.weight[:,h*64:(h+1)*64].float()
            delta[h]=(b['alpha'][:,h-7,None]*z)@proj.T
        for i in MLPS:
            if i==drop or mode=='only20' and i!=20:continue
            incoming=[v for h,v in delta.items() if mode!='graph' or [h,i] in self.edges]
            if not incoming:continue
            layer=self.s.layers[i]
            x=b[i]
            def calc(y):return layer.mlp(layer.post_attention_layernorm(y.bfloat16())).float()
            delta[i]=calc(x.float()+sum(incoming))-calc(x)
        return self.project(b['E22'].float()+sum(delta.values()))

    def answer(self,r=None,e=None,rh=PAIR,eh=READ,kr=None,ke=None,when='all'):
        b=self.source
        def config(batch,add):
            if batch.i==0 or when!='all' and batch.i!=when:return
            if kr is not None:batch.past.layers[16].keys[:,:,batch.r]=kr
            if ke is not None:batch.past.layers[22].keys[:,:,batch.r+1]=ke
            if r is not None:batch.value_edge(add,r,heads=rh)
            if e is not None:batch.value_edge(add,e,heads=eh,offset=1,layer=22)
        return b.run(config,steps=4)
    def evaluate(self):
        b,d=self.b,self.d
        r,e=d['v16'],d['v22']
        arms=dict(clean=self.clean,target=self.target)
        def add(k,*args,**kw):arms[k]=self.answer(*args,**kw)
        add('same',b['v16'],b['v22'])
        assert torch.equal(arms['same'],self.clean)
        add('R',r)
        add('E',None,e)
        add('both',r,e)
        add('both_pair',r,e,eh=READ[:2])
        add('all',r,e,ALL,ALL)
        add('keys',None,None,kr=d['k16'],ke=d['k22'])
        add('all_kv',r,e,ALL,ALL,kr=d['k16'],ke=d['k22'])
        add('e_key',r,e,ke=d['k22'])
        add('r_key',r,e,kr=d['k16'])
        add('tens_only',r,e,when=1)
        add('units_only',r,e,when=2)
        for h in READ:add('dropE'+str(h),r,e,eh=tuple(k for k in READ if k!=h))
        for h in PAIR:add('dropR'+str(h),r,e,rh=tuple(k for k in PAIR if k!=h))
        add('mean',self.code)
        add('mean_actual',self.code,e)
        for mode in ('graph','only20','dense'):
            v,k=self.estimate(mode)
            add(mode,self.code,v)
            add(mode+'_key',self.code,v,ke=k)
            if mode=='graph':
                add('graph_E',None,v)
                add('graph_rest',self.code,v,eh=tuple(h for h in ALL if h not in READ))
                add('graph_full',self.code,v,eh=ALL)
        for h in PAIR+MLPS:
            v,k=self.estimate(drop=h)
            add(f'miss{h}',self.code,v)
        for i in MLPS:
            dy=d['y'+str(i)].float()-b['y'+str(i)].float()
            v,_=self.project(b['E22'].float()+dy)
            add(f'only_delta{i}',r,v)
            v,_=self.project(d['E22'].float()-dy)
            add(f'no_delta{i}',r,v)
        return arms

@torch.inference_mode()
def main():
    s=Model()
    book=codebook(s)
    path=ROOT.parent/'circuit/data/selection.json.gz'
    edges=json.load(gzip.open(path))['edges']
    pairs=continuations('test')
    out=dict(meta=metadata(),edges=edges,heads=READ,pairs=pairs,ids={},bs=100)
    for part in chunks(pairs,100):
        t=State(s,part,book,edges)
        for k,v in t.evaluate().items():out['ids'].setdefault(k,[]).extend(v.tolist())
        print(time.ctime(),len(out['ids']['clean']),torch.cuda.max_memory_allocated()/2**30,flush=True)
        del t
    archive(ROOT/'data/relay.json.gz',out)

if __name__=='__main__':main()
