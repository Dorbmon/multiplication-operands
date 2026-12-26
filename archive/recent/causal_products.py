"""Intervene in a natural target MLP, keeping all other computation native."""
import sys,time
import torch
import torch.nn.functional as F
from short_sequence import followup_model
from runtime import archive
from scoring import load,Scores
from panel import rectangles,extra_rectangles,ALT_PREFIX
from repeat import set_prefix
from interactions import Capture
from interchange import hooks
from bilinear import products,match,sign_noise
from product_plan import LAYERS,ARMS

class Product(Capture):
    def __init__(self,s,site,receiver,mode):
        super().__init__(s,site)
        self.receiver=receiver
        self.mode=mode
        self.gen=torch.Generator(device='cuda').manual_seed(314)
        norm=s.m.model.norm
        self.gain=norm(torch.ones_like(norm.weight)[None]).float()[0]
        digits=s.m.lm_head.weight[s.digits].float()*self.gain
        self.digits=digits
        self.basis=torch.linalg.qr((digits[:9]-digits.mean(0)).T.double()).Q.float()
        self.random=torch.linalg.qr(torch.randn(len(self.basis),9,device='cuda',generator=self.gen,dtype=torch.float64)).Q.float()
        assert self.basis.shape==self.random.shape
        assert len(ARMS)%8==0

    def collect(self,part):
        self.n=len(part)
        s=self.s
        facts=list(zip(*[[(n,b),(m,b),(n,d),(m,d)] for n,b,m,d in part]))
        targets=[n*b for n,b in facts[-1]]
        clean=[s.batch(g,[n*b for n,b in g]) for g in facts]
        if self.mode=='natural':
            counter=[s.batch(g,targets) for g in facts]
        else:
            assert self.mode=='repeat' and self.i==19 and self.receiver==23
            counter=[s.batch(facts[0],targets)]*4
        inputs=torch.cat(clean+counter)
        assert inputs.size(1)==self.e+4 and self.r+1==self.e
        assert torch.equal(inputs[:self.n,self.r],torch.tensor([s.digits[b] for n,b in facts[0]],device=inputs.device))
        receiver=s.layers[self.receiver]
        q={}
        kwargs={}
        with hooks() as add:
            if self.mode=='repeat':
                for i in [self.i,self.receiver]:
                    att=s.layers[i].self_attn
                    add(att.v_proj,self.value)
                    add(att.o_proj,self.restore,pre=True)
            def save(k,h):q[k]=self.group(h)[4:,:,s.e:].clone()
            add(receiver.post_attention_layernorm,lambda m,a,h:save('x',a[0]))
            add(receiver.mlp,lambda m,a,h:save('z',a[0]))
            add(receiver.mlp,lambda m,a,h:save('y',h))
            def cache(m,a,h):q['hidden']=self.group(h)[7].clone()
            add(receiver,cache)
            for i in range(self.receiver+1,len(s.layers)):
                def remember(m,args,kw,h,i=i):kwargs[i]=kw
                add(s.layers[i],remember,kw=True)
            h=s.m.model(inputs,use_cache=False).last_hidden_state
            y=self.group(self.ids(h))
        if self.mode=='natural':
            assert torch.equal(y[3],y[7])
            assert torch.equal(y[:4,:,0],y[4:,:,0])
        return q,kwargs,y

    def compute(self,q):
        layer=self.s.layers[self.receiver]
        mlp=layer.mlp
        x,z,y=[q[k] for k in ('x','z','y')]
        def plus(t):return t[1].float()+t[2].float()-t[0].float()
        l,r=products(mlp,z)
        w=mlp.down_proj.weight.float()
        c=F.linear(l+r,w)
        B,J=y[0].float(),y[3].float()
        O=plus(y)
        G=mlp(plus(z).to(x.dtype)).float()
        N=mlp(layer.post_attention_layernorm(plus(x).to(x.dtype))).float()
        Gminus=G-(O+c)
        norm=N-G
        scrambled=sign_noise(l+r,w,c,self.gen)
        noise=match(torch.randn(c.shape,device='cuda',generator=self.gen),c)
        digit=(c@self.basis)@self.basis.T
        control=match((c@self.random)@self.random.T,digit)
        rest=c-digit
        early=c.clone()
        early[:,1:]=0.
        writes=dict(same=J,sum=O,mixed=O+c,no_c=J-c,input=N,no_local=J-(N-O),no_gate=J-Gminus,no_norm=J-norm,
                matched=B+match(J-c-B,J-B),noise=J-noise,sign=J-scrambled,reverse=O-c,
                sum_noise=O+noise,sum_sign=O+scrambled,sum_matched=B+match(O-B,O+c-B),mixed_matched=B+match(O+c-B,J-B),
                no_digit=J-digit,no_other=J-rest,sum_digit=O+digit,sum_other=O+rest,
                first_only=J-early,later_only=J-(c-early),rand_sub=J-control,sum_rand_sub=O+control)
        assert list(writes)==ARMS
        def length(v):return v.norm(dim=-1)
        for a,b in [(c,scrambled),(c,noise),(control,digit),(writes['matched']-B,J-B),
                    (writes['sum_matched']-B,O+c-B),(writes['mixed_matched']-B,J-B)]:
            assert torch.allclose(length(a),length(b),rtol=1e-4,atol=1e-5)
        diag=dict(mixed=length(c),projection=length(digit),delta=length(J-O),
                align=(c*(J-O)).sum(-1),scale=length(J-B))
        return writes,diag

    def run(self,part):
        q,kw,y=self.collect(part)
        result=dict(zip(['base','X','Y','goal','B','L','R','J'],y))
        writes,diag=self.compute(q)
        for j in range(0,len(ARMS),8):
            names=ARMS[j:j+8]
            x=q['hidden'][None].repeat(8,1,1,1)
            new=torch.stack([writes[name] for name in names]).to(x.dtype)
            x[:,:,self.s.e:]=q['x'][3][None]+new
            if j==0:assert torch.equal(x[0],q['hidden'])
            x=x.flatten(0,1)
            for i in range(self.receiver+1,len(self.s.layers)):
                x=self.s.layers[i](x,**kw[i])
            ids=self.group(self.ids(self.s.m.model.norm(x)))
            result.update(zip(names,ids))
        assert torch.equal(result['same'],result['J'])
        assert all(t.shape==(self.n,4)for z in (result,diag)for t in z.values())
        return result,diag

@torch.inference_mode()
def main(key,bs,modes):
    torch.set_float32_matmul_precision('highest')
    s=followup_model(key)
    assert all(next(l.parameters()).is_cuda for l in s.layers)
    dev=Scores(load(key+'_dev'))
    site=dev.select()['full']
    for mode in modes:
        for receiver in LAYERS[key]:
            p=Product(s,site,receiver,mode)
            for phase,cases in [('original',rectangles()),('extra',extra_rectangles())]:
                prefix=ALT_PREFIX if mode=='repeat' and phase=='extra' else dev.o['meta']['prefix']
                set_prefix(s,prefix)
                obj=dict(meta={**s.meta(),'prefix':prefix},site=site,receiver=receiver,mode=mode,
                         phase=phase,cases=cases,bs=bs,ids={},stats={})
                for j in range(0,len(cases),bs):
                    result,diag=p.run(cases[j:j+bs])
                    for name,values in [('ids',result),('stats',diag)]:
                        for k,v in values.items():obj[name].setdefault(k,[]).extend(v.tolist())
                    print(key,mode,receiver,phase,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
                archive(f'{key}_product_{mode}_{receiver}_{phase}',obj)
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]),sys.argv[3:])
