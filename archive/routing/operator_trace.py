"""Expose O to designated layers, leaving the later R and E states live."""
import torch,sys,time
from plan import PREFIX,directed,grid,scan
from query import Model,metadata,archive,hooks,ROOT,tokens,Done,Probe
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

class Trace(Probe):
    def __init__(self,s,width):
        super().__init__(s)
        self.width=width
        self.count=width+2
        self.device='cuda'
    def group(self,x):return x.unflatten(0,(self.count,self.n))
    def project(self,x):
        a=self.a
        y=self.l.input_layernorm(x)
        def projection(f):return f(y).unflatten(-1,(-1,64)).transpose(1,2)
        rope=self.s.m.model.rotary_emb(y,torch.arange(self.start,self.start+3,device=y.device)[None])
        q,k=apply_rotary_pos_emb(projection(a.q_proj),projection(a.k_proj),*rope)
        k=torch.cat([self.prefix.layers[16].keys,k],2)
        z=(q[:,7:9,-1:].float()@k[:,1:2].float().transpose(-1,-2)).squeeze(-2)*a.scaling
        return self.group(z.softmax(-1)[:,:,-2])
    def start_at(self,x,i):
        z=self.group(x.clone())
        if self.branches.numel():
            z[self.branches,:,0]=z[self.states[:,i],:,0]
        if self.keepR is not None:z[self.keepR,:,1]=z[0,:,1]
        if self.keepE is not None:z[self.keepE,:,2]=z[0,:,2]
        return z.flatten(0,1)
    def setup(self,arms):
        self.names=['base','target']+list(arms)
        items=[(self.names.index(k),v)for k,v in arms.items() if v is not None]
        self.branches=torch.tensor([n for n,_ in items],device='cuda')
        self.states=torch.tensor([[int(i in row)for i in range(17)] for _,row in items],device='cuda')
        self.keepR=self.names.index('keepR')if 'keepR'in arms else None
        self.keepE=self.names.index('keepE')if 'keepE'in arms else None
    def install(self,add):
        for i in range(17):
            add(self.s.layers[i],lambda m,a,i=i:(self.start_at(a[0],i),*a[1:]),pre=True)
        for key,mod in [('M0',self.s.layers[0].mlp),('A0',self.s.layers[0].self_attn.o_proj)]:
            if key in self.names:
                def change(m,a,h,key=key):
                    z=self.group(h.clone())
                    z[self.names.index(key),:,0]=z[1,:,0]
                    return z.flatten(0,1)
                add(mod,change)
    def compute(self,x,sub):
        self.setup(sub)
        out=[]
        def measure(m,a):
            out.append(self.project(a[0]))
            raise Done
        self.prefix.crop(self.start)
        with hooks()as add:
            self.install(add)
            add(self.l,measure,pre=True)
            try:self.s.m.model(x,past_key_values=self.prefix,use_cache=True)
            except Done:pass
        result,=out
        return dict(zip(self.names,result))
    def run(self,rows,plan):
        self.n=len(rows)
        t=tokens(self.s,rows)
        init=t[0,:,:-3].repeat(self.count,1)
        self.start=init.shape[1]
        self.prefix=self.s.m.model(init,use_cache=True).past_key_values
        names=list(plan)
        all_modes=[]
        for a,b in directed():
            x=t[a,:,-3:].repeat(self.count,1)
            self.group(x)[1]=t[b,:,-3:]
            out={}
            for j in range(0,len(plan),self.width):
                y=self.compute(x,{k:plan[k] for k in names[j:j+self.width]})
                for k,v in y.items():
                    if k in out:assert torch.equal(out[k],v)
                    out[k]=v
            assert torch.equal(out['base'],out['null'])
            assert torch.equal(out['target'],out['all'])
            all_modes.append(torch.stack([out[k]for k in ['base','target']+names],dim=1))
        del self.prefix
        return torch.stack(all_modes,1).tolist()

@torch.inference_mode()
def run(s,p,plan,bs,splits,path,selection=None):
    o=dict(meta=metadata(),prefix=PREFIX,directions=directed(),plan=plan,bs=bs,width=p.width,selection=selection)
    for name in splits:
        cases=grid(name)
        estimates=[]
        for j in range(0,len(cases),bs):
            estimates.extend(p.run(cases[j:j+bs],plan))
            print(name,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        o[name]=dict(cases=cases,weights=estimates)
    archive(ROOT/'data'/(path+'.json.gz'),o)

def main(bs,width):
    s=Model(PREFIX)
    run(s,Trace(s,width),scan(),bs,['dev','test'],'trace')
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
