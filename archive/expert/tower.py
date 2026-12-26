"""Cache block 32 at E, intervene inside one expert, then run the original upper blocks."""
import math
import time
import numpy as np
import torch
import torch.nn.functional as F
from plan import EXPERT,SITE,grid,pack,summary
from fixed_groups import _group_mm
from transformers.integrations import moe
from consensus import capture_terms
from interchange import hooks
from repeat import set_prefix

def single(x,w):
    """Identical matrix multiplication to fixed_groups, with just one active group."""
    assert x.ndim==2 and x.shape[1]==w.shape[1]
    assert x.is_contiguous() and w.is_contiguous()
    assert x.dtype==w.dtype==torch.bfloat16
    m,k=x.shape
    n=w.size(0)
    blocks=math.ceil(m/32)
    y=x.new_empty(m,n)
    ends=torch.full((256,),blocks,device=x.device,dtype=torch.int32)
    offsets=torch.full_like(ends,m)
    _group_mm[(blocks,n//128)](x,w,y,offsets,ends,k,n,32,128,64,num_warps=4,num_stages=3)
    return y

class Tower:
    def __init__(self,s,bs,prefix,window=12):
        self.s=s
        self.i=SITE
        self.bs=bs
        self.window=window
        self.layer=s.layers[SITE]
        self.suffix=list(range(SITE+1,len(s.layers)))
        assert len(self.suffix)==7 and all(s.layers[i].ple is None for i in self.suffix)
        set_prefix(s,prefix)
        self.facts=grid()
        self.kw={}
        self.down=None
        self.capture()
    def score(self,h):
        out=self.s.m.lm_head(h[:,-1].contiguous())
        return out.argmax(-1),out[:,self.s.digits].float()

    def capture(self):
        s=self.s
        store={}
        self.info={}
        for i in range(0,len(self.facts),self.bs):
            part=self.facts[i:i+self.bs]
            n=len(part)
            token=s.batch(part+[part[0]]*(self.bs-n))
            def put(k,t):store.setdefault(k,[]).append(t[:n].clone())
            def reshape(x):return x.view(self.bs,-1,x.size(-1))[:,-1].contiguous()
            def hyper(m,a,h):
                state,skip,inject=h
                put('input',state[:,-1])
                put('skip',skip[:,-1])
                put('coefficient',inject[:,-1])
            def routing(m,a,h):
                self.index=reshape(h[2])
                self.weights=reshape(h[1])
                put('index',self.index)
                put('weight',self.weights)
            def shared(m,a,h):
                if m is self.layer.mlp.shared_expert:self.extra=reshape(h)
                else:self.extra_gate=reshape(h)
            def inspect(m,a,h):
                ex=m.experts
                x=a[0][:,-1].contiguous()
                with capture_terms()as records:
                    base=ex(x,self.index,self.weights)
                assert len(records)==1
                terms=records[0]
                fixed=torch.sigmoid(self.extra_gate)*self.extra
                assert torch.equal(base+fixed,h[:,-1])
                if self.down is None:
                    self.down=ex.down_proj[EXPERT].clone()
                    self.up=ex.gate_up_proj[EXPERT].clone()
                t=single(x,self.up)
                g,u=t.chunk(2,dim=-1)
                g=ex.act_fn(g)
                z=g*u
                assert torch.equal(z,ex._apply_gate(t))
                y=single(z,self.down)
                selected=self.index==EXPERT
                assert torch.equal(y[selected.any(-1)],terms[selected])
                raw=F.linear(x.float(),self.up.float())
                g0,u0=raw.chunk(2,-1)
                for key,val in [('terms',terms),('fixed',fixed),('g',g),('u',u),('z',z),('g0',g0),('u0',u0),
                                ('mlp',h[:,-1])]:
                    put(key,val)
            def cache(j):
                def save(m,args,kw,h):
                    assert kw.get('cache')is None
                    self.kw[j]=kw
                return save
            with hooks()as add:
                add(self.layer.mlp_hyper_connection,hyper)
                mlp=self.layer.mlp
                add(mlp.gate,routing)
                for m in (mlp.shared_expert,mlp.shared_expert_gate):add(m,shared)
                add(mlp,inspect)
                add(self.layer,lambda m,a,y:put('state',y))
                for j in self.suffix:add(s.layers[j],cache(j),kw=True)
                h=s.m.model(token,use_cache=False).last_hidden_state
            pred,logits=self.score(h)
            put('native',pred)
            put('digits',logits)
            print('collect',i,n,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        self.b={k:torch.cat(a)for k,a in store.items()}
        b=self.b
        expected=b['skip']+(b['mlp'][:,None]*b['coefficient'][:,:,None]).flatten(-2)
        assert torch.equal(b['state'][:,-1],expected)
        assert torch.equal(single(b['z'],self.down)[(b['index']==EXPERT).any(1)],b['terms'][b['index']==EXPERT])
        self.obs={k:b[k].tolist()for k in ('index','weight','native','digits')}
        for k in ('z','g','u','g0','u0'):self.obs[k]=pack(self.array(k))

    def array(self,k):return self.b[k].float().cpu().numpy().astype(float)

    def edit(self,ids,z):
        b=self.b
        z=z.to(torch.bfloat16).contiguous()
        y=single(z,self.down)
        mask=b['index'][ids]==EXPERT
        parts=torch.where(mask[:,:,None],y[:,None,:],b['terms'][ids])
        changed=moe._weighted_sum(parts,b['weight'][ids])+b['fixed'][ids]
        out=b['state'][ids]
        out[:,-1]=b['skip'][ids]+(changed[:,None,:]*b['coefficient'][ids,:,None]).flatten(-2)
        same=(z==b['z'][ids]).all(1)|~mask.any(1)
        assert torch.equal(out[same,-1],b['state'][ids[same],-1])
        return out

    def finish(self,x):
        s=self.s
        assert len(x)%self.bs==0
        # Call the actual module once per group to stage its parameters.
        # Its .forward then reuses the resident weights. The only layer
        # that reads prompt IDs directly is before block 32.
        for j in self.suffix:
            layer=s.layers[j]
            kw=self.kw[j]
            for off,rows in enumerate(x.split(self.bs)):
                f=layer if off==0 else layer.forward
                h=f(rows,**kw)
                rows.copy_(h)
                del h
        result=[self.score(s.m.model.hyper_connection_mixer(q))for q in x.split(self.bs)]
        return [torch.cat(v)for v in zip(*result)]

    def answer(self,index,proposals,progress=None):
        n=len(index)
        B=self.bs
        keys=list(proposals)
        assert all(t.shape==(n,512)and np.isfinite(t).all()for t in proposals.values())
        assert np.array_equal(proposals['same'],self.array('z')[index])
        shape=(len(keys),n)
        inds=np.tile(index,len(keys))
        p=np.concatenate([y.astype(np.float32)for y in proposals.values()])
        assert p.shape==(n*len(keys),512)
        def run(start,stop):
            ids=torch.as_tensor(inds[start:stop],device='cuda')
            z=torch.as_tensor(p[start:stop],device='cuda')
            m=len(ids)
            if m%B:
                ids=torch.cat([ids,ids[:1].expand(B-m%B)])
                z=torch.cat([z,z[:1].expand(B-m%B,512)])
            x=self.edit(ids,z)
            tokens,digits=self.finish(x)
            base=(z.bfloat16()==self.b['z'][ids]).all(1)|~(self.b['index'][ids]==EXPERT).any(1)
            assert torch.equal(tokens[base],self.b['native'][ids[base]])
            assert torch.equal(digits[base],self.b['digits'][ids[base]])
            return tokens[:m].tolist(),digits[:m].tolist()
        outputs=[]
        for j in range(0,len(inds),self.window*B):
            end=min(j+self.window*B,len(inds))
            call=lambda:run(j,end)
            y=call()if progress is None else progress(j,call)
            outputs.append(y)
            print('test',j,end,len(inds),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        a,b=[np.concatenate(v)for v in zip(*outputs)]
        y=a.reshape(*shape)
        w=b.reshape(*shape,10)
        assert np.array_equal(y[keys.index('same')],np.asarray(self.obs['native'])[index])
        assert np.array_equal(w[keys.index('same')],np.asarray(self.obs['digits'])[index])
        return dict(ids=dict(zip(keys,y.tolist())),scores=dict(zip(keys,w.tolist())),summary=summary(proposals))
