"""Rank scalar changes on three-digit development answers only."""
import sys
import time
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from sparsity import ROOT,DATA,WIDTH,BLOCKS,encode,digest,batches,rows,PROMPTS
sys.path[:0]=[str(ROOT.parent/'circuit'),str(ROOT.parent)]
from engine import Model,Batch,archive,metadata,rotate_half
from circuit_test import codebook
from recent.batches import Resume

LATE=(0,4,6)
STEPS=16

def projection(m,heads):
    return torch.stack([m.o_proj.weight[:,64*j:64*(j+1)].float().T for j in heads])

class Layer:
    def __init__(self,m):
        z=m.post_attention_layernorm
        self.eps=z.variance_epsilon
        self.v=m.mlp.down_proj.weight.float()
        self.g=m.mlp.gate_proj.weight.float()*z.weight.float()
        self.u=m.mlp.up_proj.weight.float()*z.weight.float()
    def calc(self,r):
        q=r*(r.square().mean(-1,keepdim=True)+self.eps).rsqrt()
        return F.silu(q@self.g.T)*(q@self.u.T)

class Weights:
    def __init__(self,s):
        self.layers=[Layer(s.layers[j])for j in BLOCKS]
        m=s.layers[22]
        self.late=projection(m.self_attn,LATE)
        self.r=projection(s.layers[16].self_attn,[7,8])
        self.ek=m.self_attn.k_proj.weight[:64].float()*m.input_layernorm.weight.float()
        self.ev=m.self_attn.v_proj.weight[:64].float()*m.input_layernorm.weight.float()
        self.eps=m.input_layernorm.variance_epsilon
        self.last=s.m.model.norm.variance_epsilon
        self.read=s.m.lm_head.weight[15:25].float()*s.m.model.norm.weight.float()

class Trace:
    @torch.no_grad()
    def __init__(self,s,w,book,group):
        self.w=w
        self.n=len(group)
        self.b=Batch(s,[(n,b)for n,b,d in group])
        ids=torch.tensor([[int(j)+15 for j in str(n*d)]for n,b,d in group],device='cuda')
        self.goal=ids-15
        self.value=book[[d-1 for n,b,d in group],1]
        self.tape={j:[]for j in (*BLOCKS,'end','input')}
        self.clean,logits=self.b.run(self.capture,steps=3,teacher=ids,log=True)
        self.prev=[torch.stack(self.tape[j],1)for j in BLOCKS]
        self.gated=[m.calc(x)for m,x in zip(w.layers,self.prev)]
        self.final=torch.stack(self.tape['end'],1)
        self.difference=torch.stack(self.tape['input'],1)
        self.base=self.logits(self.final)
        self.discrepancy=float((self.base-logits).abs().max())
        assert self.discrepancy<1.0

    def capture(self,b,add):
        def multiplier(t,weights,head,cache):
            a=weights[:,7:9,b.r]
            dv=self.value-cache.values[:,1,b.r].float()
            shift=torch.einsum('bh,bd,hdi->bi',a,dv,self.w.r)
            self.tape['input'].append(shift)
        b.value_edge(add,None,collect=multiplier)
        def keep(tag,x):self.tape[tag].append(x[:,-1].float().clone())
        add(b.model.m.model.norm,lambda m,a:keep('end',a[0]),pre=True)
        for j in BLOCKS:
            add(b.layers[j].post_attention_layernorm,lambda m,a,j=j:keep(j,a[0]),pre=True)
        layer=b.layers[22]
        if b.i==0:
            def residual(m,a):self.e=a[0][:,-1].float().clone()
            def position(m,a,kw):
                c,s=kw['position_embeddings']
                self.rope=(c[:,-1,None].float(),s[:,-1,None].float())
            add(layer,residual,pre=True)
            add(layer.self_attn,position,pre=True,with_kwargs=True)
        if b.i!=1:return
        att=layer.self_attn
        t={}
        def record(m,a,kw):t['rotation']=kw['position_embeddings']
        def query(m,a,y):
            c,s=t['rotation']
            q=y.view(self.n,1,14,64).transpose(1,2)
            self.q=(q*c[:,None]+rotate_half(q)*s[:,None])[:,list(LATE),0].float()
        def take(m,a):
            cache=b.past.layers[22]
            e=b.r+1
            k=cache.keys[:,0].float()
            v=cache.values[:,0].float()
            logits=(self.q@k.transpose(1,2))*att.scaling
            other=logits.clone()
            other[:,:,e]=-torch.inf
            self.odds=logits[:,:,e]-torch.logsumexp(other,-1)
            self.relative=v[:,e:e+1]-other.softmax(-1)@v
        add(att,record,pre=True,with_kwargs=True)
        add(att.q_proj,query)
        add(att.o_proj,take,pre=True)

    def write(self,d):
        def norm(x):return x*(x.square().mean(-1,keepdim=True)+self.w.eps).rsqrt()
        # Key/value biases cancel in this difference.
        dx=norm(self.e+d[:,0])-norm(self.e)
        k=(dx@self.w.ek.T)[:,None,:]
        c,s=self.rope
        dk=k*c+rotate_half(k)*s
        dv=dx@self.w.ev.T
        new=(self.odds+(self.q*dk).sum(-1)/8).sigmoid()
        head=(new-self.odds.sigmoid())[:,:,None]*self.relative+new[:,:,None]*dv[:,None,:]
        out=torch.einsum('bhd,hdi->bi',head,self.w.late)
        return torch.stack([d[:,0],d[:,1]+out,d[:,2]],1)
    def logits(self,r):
        return (r@self.w.read.T)*(r.square().mean(-1,keepdim=True)+self.w.last).rsqrt()
    def objective(self,mask,with_act=False):
        d=self.difference
        norms=[]
        for i,j in enumerate(BLOCKS):
            if j==22:d=self.write(d)
            layer=self.w.layers[i]
            z=layer.calc(self.prev[i]+d)-self.gated[i]
            if with_act:
                norms.append(z.double().square().sum((0,1))*layer.v.double().square().sum(0))
            d=d+(z*mask[:,i,None,:])@layer.v.T
        logits=self.logits(self.final+d)
        value=logits.gather(2,self.goal[:,:,None]).squeeze(-1)-logits.mean(-1)
        return value.sum(1),norms
    def rank(self):
        shape=(self.n,len(BLOCKS),WIDTH)
        g=torch.zeros(shape,dtype=torch.float64,device='cuda')
        u,v=np.polynomial.legendre.leggauss(STEPS)
        for at,wt in zip((u+1)/2,v/2):
            r=torch.full(shape,float(at),device='cuda',requires_grad=True)
            value,_=self.objective(r)
            deriv,=torch.autograd.grad(value.sum(),r)
            g+=deriv.double()*wt
            del r,deriv,value
        first,_=self.objective(torch.zeros(shape,device='cuda'))
        last,norms=self.objective(torch.ones(shape,device='cuda'),True)
        actual=g.sum((1,2))
        return dict(first=first.tolist(),last=last.tolist(),sum=actual.tolist(),
                    discrepancy=self.discrepancy,integral=encode(g.square().sum(0).cpu().numpy()),
                    norm=encode(torch.stack(norms).cpu().numpy()))

def main(bs=64):
    s=Model()
    s.m.requires_grad_(False)
    assert s.prefix==PROMPTS[0]
    w=Weights(s)
    book=codebook(s)
    base=dict(meta=metadata(),steps=STEPS,bs=bs,rows=rows('dev'),prefix=s.prefix)
    obj=dict(base,parts=[])
    save=Resume('sparse_rank',dict(base,sha=digest()),[])
    for i,g in batches('dev',bs):
        r=save(i,lambda:Trace(s,w,book,g).rank())
        obj['parts'].append(r)
        a=np.array(r['sum'])
        b=np.array(r['last'])-np.array(r['first'])
        print(i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,round(np.linalg.norm(a-b)/np.linalg.norm(b),8),flush=True)
    archive(DATA/'rank.json.gz',obj)
if __name__=='__main__':main()
