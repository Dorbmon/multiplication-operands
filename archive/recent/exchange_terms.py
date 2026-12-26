"""Can a mixed term from three inputs change a fourth calculation predictably?"""
import sys,time
import torch
import torch.nn.functional as F
from short_sequence import followup_model
from runtime import archive
from interchange import hooks
from product_plan import LAYERS
from matched import panel,facts,ARMS
from bilinear import match

class Exchange:
    def __init__(self,s,receiver,bs,rows):
        self.s=s
        self.i=receiver
        self.bs=bs
        self.gen=torch.Generator(device='cuda').manual_seed(5137)
        self.norm=s.m.model.norm
        gain=self.norm(torch.ones_like(self.norm.weight)[None]).float()[0]
        self.digits=s.m.lm_head.weight[s.digits].float()*gain
        self.basis=torch.linalg.qr((self.digits[:9]-self.digits.mean(0)).T.double()).Q.float()
        self.vocab=sorted(set(f for row in rows for r in row for f in facts(r)))
        ids={f:i for i,f in enumerate(self.vocab)}
        self.data=torch.tensor([[[ids[f] for f in facts(r)] for r in row] for row in rows],device='cuda')
        self.layer=s.layers[receiver]
        self.kw={}
        self.weights=self.layer.mlp.down_proj.weight.float()
        self.capture()

    def project(self,h):
        m=self.layer.mlp
        x=h.float()
        return m.act_fn(F.linear(x,m.gate_proj.weight.float())),F.linear(x,m.up_proj.weight.float())

    def capture(self):
        s=self.s
        store={k:[] for k in ('x','g','v','y','hidden','tokens')}
        for i in range(0,len(self.vocab),self.bs):
            rows=self.vocab[i:i+self.bs]
            n=len(rows)
            ids=s.batch(rows+[rows[0]]*(self.bs-n))
            def keep(name,t):store[name].append(t[:n].clone())
            def take(m,a,h):
                g,v=self.project(a[0][:,-1])
                keep('g',g)
                keep('v',v)
                keep('y',h[:,-1])
            with hooks() as add:
                add(self.layer.post_attention_layernorm,lambda m,a,h:keep('x',a[0][:,-1]))
                add(self.layer.mlp,take)
                add(self.layer,lambda m,a,h:keep('hidden',h))
                for j in range(self.i+1,len(s.layers)):
                    def remember(m,a,kw,h,j=j):self.kw[j]=kw
                    add(s.layers[j],remember,kw=True)
                h=s.m.model(ids,use_cache=False).last_hidden_state
                keep('tokens',s.m.lm_head(h[:,-1].contiguous()).argmax(1))
        self.bank={k:torch.cat(y) for k,y in store.items()}
        b=self.bank
        assert torch.equal(b['x']+b['y'],b['hidden'][:,-1])

    def term(self,idx):
        def get(k):return self.bank[k][idx[:,:3]].float().unbind(1)
        g0,gl,gr=get('g')
        v0,vl,vr=get('v')
        y0,yl,yr=get('y')
        c=F.linear((gl-g0)*(vr-v0)+(gr-g0)*(vl-v0),self.weights)
        return c,yl+yr-y0

    def intervene(self,indices):
        a,b,control=indices.unbind(1)
        target=a[:,3]
        bank=self.bank
        ca,oa=self.term(a)
        cb,ob=self.term(b)
        cc,_=self.term(control)
        delta=cb-ca
        old=bank['y'][target].float()
        new=bank['y'][b[:,3]].float()
        digit=(delta@self.basis)@self.basis.T
        def matched(change):
            assert (change.norm(dim=-1)>0).all()
            result=match(change,delta)
            assert torch.allclose(result.norm(dim=-1),delta.norm(dim=-1),atol=1e-5,rtol=1e-4)
            return result
        writes=dict(same=old,whole=new,delete=old-ca,change=old+delta,control=old+cc-ca,
                 matched=old+matched(cc-ca),negative=old-delta,additive=old+matched(ob-oa),
                 keep_size=old+match(cb,ca)-ca,digit=old+digit,other=old+(delta-digit),
                 random=old+matched(torch.randn(delta.shape,generator=self.gen,device='cuda')),add_only=old+cb)
        assert list(writes)==ARMS
        out={}
        for name,y in writes.items():
            x=bank['hidden'][target]
            x[:,-1]=bank['x'][target]+y.to(x.dtype)
            for j in range(self.i+1,len(self.s.layers)):
                x=self.s.layers[j](x,**self.kw[j])
            h=self.norm(x)
            logits=self.s.m.lm_head(h[:,-1].contiguous())
            out[name]=logits.argmax(1),logits[:,self.s.digits].float()
        assert torch.equal(out['same'][0],bank['tokens'][target])
        return out

    def run(self):
        indices=self.data[:,[[0,1,2],[1,0,3]]].flatten(0,1)
        ids={k:[] for k in ARMS}
        scores={k:[] for k in ARMS}
        for j in range(0,len(indices),self.bs):
            ix=indices[j:j+self.bs]
            part=torch.cat([ix,ix[:1].expand(self.bs-len(ix),-1,-1)])
            for k,(tokens,logits) in self.intervene(part).items():
                ids[k].extend(tokens[:len(ix)].tolist())
                scores[k].extend(logits[:len(ix)].tolist())
            print(self.s.key,self.i,j,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        return dict(ids=ids,digit_logits=scores,facts=self.vocab,natural=self.bank['tokens'].tolist())

@torch.inference_mode()
def main(key,bs):
    torch.set_float32_matmul_precision('highest')
    s=followup_model(key)
    assert all(next(l.parameters()).is_cuda for l in s.layers)
    rows=panel()
    for layer in LAYERS[key]:
        a=Exchange(s,layer,bs,rows)
        out=a.run()
        archive(f'{key}_swap_{layer}',dict(meta=s.meta(),cases=rows,receiver=layer,bs=bs,**out))
        del a
if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
