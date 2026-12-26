"""Train on the last three queries, then replay with the native greedy decoder."""
import sys
import torch
from split_plan import ROOT,SPECS,codes
sys.path[:0]=[str(ROOT.parent/'circuit'),str(ROOT.parent)]
from engine import Batch, Model, metadata, archive
from circuit_test import codebook

def setup():
    s=Model()
    s.m.requires_grad_(False).eval()
    table=codebook(s)[:,1]
    assert table.shape==(9,64)
    _,d,v=torch.linalg.svd(table.double()-table.double().mean(0),full_matrices=False)
    assert d[7]>.01 and d[8]<1e-9
    return s,table,v[:8].T.float()

def orthogonal(x,span):
    g=x.transpose(-1,-2)@x
    l,info=torch.linalg.cholesky_ex(g)
    q=torch.linalg.solve_triangular(l,x.transpose(-1,-2),upper=False).transpose(-1,-2)
    if q.size(-2)==8:q=span@q
    return q

def difference(table,rows):
    _,b,d=torch.as_tensor(rows,device='cuda').T
    return table[d-1]-table[b-1]

def divide(delta,basis):
    # delta is [case,64]. Each projector is [time,head,64,r].
    q=basis.expand(3,2,-1,-1)
    p=torch.einsum('nc,thcr->nthr',delta,q)
    high=torch.einsum('nthr,thcr->nthc',p,q)
    return torch.stack([high,delta[:,None,None,:]-high],1)

def add_read(b,add,delta):
    if b.i>=3:return
    for h in (7,8):
        def replace(t,old,h=h):
            return old.float()+delta[:,b.i,h-7,None,:]
        b.value_edge(add,replace,heads=(h,))

class Cache:
    def __init__(self,kv,ids):
        self.kv=kv
        self.ids=ids
        self.current={}
    def update(self,key,value,index,kwargs):
        if index in self.current:
            k,v=self.current[index]
        else:
            k,v=(z.index_select(0,self.ids)for z in self.kv[index])
        self.current[index]=(torch.cat([k,key],2),torch.cat([v,value],2))
        return self.current[index]

class Suffix:
    """Hold states before E fixed. Backpropagate through every later attention.

    The prompt, including R, is unchanged. The three input tokens are E,
    first digit and second digit. All three participate in short causal
    attention, so the two later queries see changes at the earlier ones.
    """
    @torch.no_grad()
    def __init__(self,s,table,rows,offset,bs=48):
        self.s=s
        self.rows=rows
        self.labels=torch.as_tensor(codes(rows)[:,2+offset*2:4+offset*2],device='cuda')
        self.delta=difference(table,rows)
        groups=[]
        for i in range(0,len(rows),bs):
            groups.append(self.prepare(rows[i:i+bs],self.labels[i:i+bs]))
        self.ref={k:torch.cat([g[k]for g in groups])for k in groups[0]}
        self.kv={j:(self.ref['k'+str(j)],self.ref['v'+str(j)])for j in range(17,24)}
        self.n=len(rows)
        self.pos=[]
        for j in range(3):
            ii=[self.r,self.r+1] if j==0 else [self.r+1+j]
            self.pos.append(s.m.model.rotary_emb(self.ref['x'],torch.tensor([ii],device='cuda')))
        self.mask=torch.zeros((1,1,2,self.r+2),dtype=torch.bfloat16,device='cuda')
        self.mask[:,:,0,-1]=torch.finfo(self.mask.dtype).min
        self.check(bs)

    def prepare(self,rows,labels):
        batch=Batch(self.s,[(n,b)for n,b,d in rows for _ in range(2)])
        self.r=batch.r
        state={k:[]for k in ('x','o','alpha','end','logits')}
        layer=self.s.layers[16]
        def trial(b,add):
            def collect(t,weights,h,cache):
                state['alpha'].append(weights[:,None,7:9,t.r].clone())
            def normalize(m,a,h):
                state['end'].append(h[:,-1:].clone())
            add(layer,lambda m,aa:state['x'].append(aa[0].clone()),pre=True)
            add(layer.self_attn.o_proj,lambda m,aa:state['o'].append(aa[0].clone()),pre=True)
            add(self.s.m.model.norm,normalize)
            b.value_edge(add,None,collect=collect)
        ids,logits=batch.run(trial,steps=3,teacher=labels.flatten(0,1),log=True)
        state['logits'].append(logits)
        z={k:torch.cat(v,1) for k,v in state.items()}
        assert z['x'].size(1)==z['o'].size(1)==4
        z['value']=batch.past.layers[16].values[:,1,self.r].float().clone()
        for i in range(17,24):
            p=batch.past.layers[i]
            z['k'+str(i)]=p.keys[:,:,:self.r].clone()
            z['v'+str(i)]=p.values[:,:,:self.r].clone()
        return z

    def output(self,ix,change):
        which=(2*ix[:,None]+torch.arange(2,device='cuda')).flatten()
        ref=self.ref
        # Match the two float32 operations of the native value hook.
        # With bf16 rounding after the update, (v+d)-v and d can land
        # on opposite sides of a midpoint in the last decimal place.
        base=ref['value'][which,None,None,:]
        d=(base+change.flatten(0,1))-base
        z=ref['o'][which].reshape(len(which),4,14,64)
        h=z.clone()
        h[:,1:,7:9]=(z[:,1:,7:9].float()+ref['alpha'][which,:,:,None]*d).to(z.dtype)
        h=h.flatten(2)
        residual=ref['x'][which]
        l=self.s.layers[16]
        past=Cache(self.kv,which)
        outputs=[]
        for step,span in enumerate([slice(0,2),slice(2,3),slice(3,4)]):
            x=residual[:,span]+l.self_attn.o_proj(h[:,span])
            x=x+l.mlp(l.post_attention_layernorm(x))
            for j in range(17,24):
                x=self.s.layers[j](x,attention_mask=self.mask if step==0 else None,
                                   position_embeddings=self.pos[step],past_key_values=past)
            outputs.append(self.s.m.model.norm(x)[:,-1:])
        return torch.cat(outputs,1)

    def logits(self,ix,q):
        x=self.output(ix,divide(self.delta[ix],q))
        return self.readout(x)
    def readout(self,x):
        # Keep exactly the native logit shape at this batch size.
        return torch.cat([self.s.m.lm_head(z)[:,:,15:25].float() for z in x.split(1,dim=1)],1)

    @torch.no_grad()
    def check(self,bs):
        orig=self.ref['end']
        frozen=[]
        for i in torch.arange(self.n,device='cuda').split(bs):
            zero=torch.zeros((len(i),2,3,2,64),device='cuda')
            frozen.append(self.output(i,zero))
        y=torch.cat(frozen)
        a=torch.cat([self.readout(z) for z in y.split(bs*2)])
        b=self.ref['logits']
        self.diagnostics=dict(mismatch=int((a.argmax(-1)!=b.argmax(-1)).sum()),
                             total=a.size(0)*3,mae=float((a-b).abs().mean()),
                             max=float((a-b).abs().max()),equal=bool(torch.equal(y,orig)))
        print('no change',self.diagnostics,flush=True)
        assert torch.equal(a,b) and torch.equal(y,orig)

    @torch.no_grad()
    def comparison(self,q,bs=48):
        # Native teacher-forced forward with the same projected reads.
        rows=self.rows[:bs]
        b=Batch(self.s,[(n,b)for n,b,d in rows for _ in range(2)])
        ix=torch.arange(bs,device='cuda')
        change=divide(self.delta[ix],q)
        _,orig=b.run(lambda t,add:add_read(t,add,change.flatten(0,1)),steps=3,teacher=self.labels[ix].flatten(0,1),log=True)
        pred=self.logits(ix,q)
        diag=dict(mae=float((pred-orig).abs().mean()),max=float((pred-orig).abs().max()),
                  mismatch=int((pred.argmax(-1)!=orig.argmax(-1)).sum()),total=len(orig)*3)
        assert torch.equal(pred,orig),diag
        return diag
