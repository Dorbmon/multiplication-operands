"""Learn which copy of a shared residual each gated channel reads. Model weights are frozen."""
import base64
from contextlib import contextmanager
from functools import partial
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.nn.attention import sdpa_kernel,SDPBackend

from runtime import Model,archive,read
from interchange import hooks
from batches import Resume
from channel_plan import SITES,targets,digest
from channel_fit_plan import training,specs,key_for,BS,STEPS,SOFT,LR
from channel_report import array


def triangular(q,k,v,*,g,beta,**kw):
    """One differentiable zero-state update on an unpadded prefix."""
    assert kw['initial_state'] is None and not kw['output_final_state']
    assert kw['use_qk_l2norm_in_kernel'] and kw.get('cu_seqlens') is None
    assert q.shape[1]<=64 and q.dtype==k.dtype==v.dtype==torch.float32
    copies,rem=divmod(v.shape[2],q.shape[2])
    assert not rem
    def normalized(z):
        z=z.transpose(1,2)
        z=z*torch.rsqrt(z.square().sum(-1,keepdim=True)+1e-6)
        return z if copies==1 else z.repeat_interleave(copies,dim=1)
    a=normalized(k)
    log=g.transpose(1,2).cumsum(-1)
    decay=torch.exp((log.unsqueeze(-1)-log.unsqueeze(-2)).tril()).tril()
    rate=beta.transpose(1,2).unsqueeze(-1)
    system=((rate*a)@a.mT)*decay
    u=torch.linalg.solve_triangular(system,rate*v.transpose(1,2),upper=False,unitriangular=True)
    scores=((normalized(q)*q.shape[-1]**-.5)@a.mT)*decay
    return (scores@u).transpose(1,2).contiguous(),None


@contextmanager
def training_kernel(s):
    if s.key=='q25':
        yield
        return
    assert s.key=='q35s'
    module=sys.modules[type(s.layers[0].linear_attn).__module__]
    original=module.torch_chunk_gated_delta_rule
    module.torch_chunk_gated_delta_rule=triangular
    try:yield
    finally:module.torch_chunk_gated_delta_rule=original


class Program:
    """Cache the reader output and the fixed upper prefix without any gradients."""
    @torch.no_grad()
    def __init__(self,s,proto,account,bs,pilot=False,rows=None):
        self.s=s
        self.account=account
        self.site=SITES[s.key]
        self.shape=(len(s.layers)-self.site,3,s.c.intermediate_size)
        self.endpoint=s.m.lm_head.weight[s.digits].contiguous()
        assert s.digits==list(range(15,25))
        rows=training() if rows is None else rows
        self.rows=rows[:bs] if pilot else rows
        truth=np.array([targets(*r)[2+2*account:4+2*account] for r in self.rows]).reshape(-1)
        self.labels=torch.tensor(np.stack([truth//100,truth//10%10,truth%10],1),device='cuda')
        self.reverse=torch.arange(len(truth),device='cuda')%2
        # The unchanged earlier input can be shared across d and the two
        # requested continuations. Compress only the positions preceding E.
        xn=[(n,b) for n,b,d in self.rows for _ in (0,1)]
        compact,inverse=np.unique(xn,axis=0,return_inverse=True)
        self.prefix_index=torch.as_tensor(inverse.reshape(-1),device='cuda')
        self.pref={}
        self.states=torch.empty((2,len(truth),3,s.c.hidden_size),device='cuda')
        self.ref=torch.empty((2,len(truth),3,10),device='cuda')
        def prefix(i,m,args,h):
            if i not in self.pref:
                self.pref[i]=torch.empty((len(compact),s.e,h.shape[-1]),dtype=h.dtype,device='cuda')
            # One write per index. Future tokens cannot change prefix states.
            self.pref[i][index]=h[take,:s.e]
        def value(m,args,v):
            a,b=v.chunk(2)
            b=b.clone()
            b[:,s.r]+=delta.reshape_as(b[:,s.r])
            return torch.cat((a,b))
        def edge(m,args):
            a,b=args[0].chunk(2)
            h=b.clone()
            h[:,:s.e]=a[:,:s.e]
            if s.key=='q25':
                h[...,:7*64]=a[...,:7*64]
                h[...,9*64:]=a[...,9*64:]
            return (torch.cat((a,h)),)
        def record(m,args):
            self.states[:,sl]=torch.stack(args[0].chunk(2))[:,:,s.e:]
        def positions(m,args,kw):
            if not hasattr(self,'rotary'):
                self.rotary=tuple(t[:1].contiguous() for t in kw['position_embeddings'])
        with hooks() as put:
            layer=s.layers[self.site]
            att=layer.self_attn
            put(att,positions,pre=True,kw=True)
            put(att.v_proj,value)
            put(att.o_proj,edge,pre=True)
            put(layer.post_attention_layernorm,record,pre=True)
            for i in range(self.site+1,len(s.layers)):put(s.layers[i].input_layernorm,partial(prefix,i))
            for off in range(0,len(self.rows),bs):
                rows=self.rows[off:off+bs]
                sl=slice(2*off,2*(off+len(rows)))
                x=s.batch(xn[sl],(truth[sl]//10).tolist())
                assert x.shape[1]==s.e+3
                _,b,d=torch.tensor(rows,device='cuda').T
                delta=(proto[d-1]-proto[b-1]).repeat_interleave(2,dim=0)
                indices,j=np.unique(inverse.reshape(-1)[sl],return_index=True)
                index=torch.tensor(indices,device='cuda')
                take=torch.tensor(j,device='cuda')
                h=s.m.model(x.repeat(2,1),use_cache=False).last_hidden_state[:,s.e:]
                self.ref[:,sl]=torch.stack(F.linear(h,self.endpoint).chunk(2))
        assert len(self.pref)==self.shape[0]-1

    def predict(self,positions,mask,share=.5):
        s=self.s
        x=self.states.index_select(1,positions)
        base=self.prefix_index.index_select(0,positions)
        for j in range(self.shape[0]):
            i=self.site+j
            layer=s.layers[i]
            if j:
                common=x[0]*(1-share)+x[1]*share
                prefix=self.pref[i].index_select(0,base)
                h=torch.cat((prefix,layer.input_layernorm(common)),dim=1)
                if hasattr(layer,'self_attn'):
                    a=layer.self_attn(h,position_embeddings=self.rotary,attention_mask=None)[0]
                else:
                    a=layer.linear_attn(hidden_states=h,attention_mask=None)
                x=x+a[:,s.e:]
            f=layer.mlp
            z=layer.post_attention_layernorm(x)
            values=f.act_fn(f.gate_proj(z))*f.up_proj(z)
            w=mask[j]
            write=f.down_proj(values[0]*(1-w)+values[1]*w)
            x=x+write
        h=s.m.model.norm(x[0]*(1-share)+x[1]*share)
        return F.linear(h,self.endpoint)

    def evaluate(self,positions,m):
        sign=self.reverse[positions][None,:,None,None].bool()
        mask=torch.where(sign,1-m[:,None],m[:,None])
        return self.predict(positions,mask)

    def objective(self,positions,m):
        logits=self.evaluate(positions,m)
        return F.cross_entropy(logits.flatten(0,1),self.labels[positions].flatten())

    def verify(self):
        diff=[]
        changes=[]
        with torch.no_grad():
            ids=torch.arange(len(self.labels),device='cuda')
            for ix in ids.split(2*BS):
                for k in range(2):
                    mask=torch.full((self.shape[0],1,1,1),float(k),device='cuda')
                    y=self.predict(ix,mask,float(k))
                    ref=self.ref[k,ix]
                    diff.append((y-ref).abs().max())
                    changes.append((y.argmax(-1)!=ref.argmax(-1)).sum())
        error=float(torch.stack(diff).max())
        switch=int(torch.stack(changes).sum())
        print('reference',self.account,error,switch,flush=True)
        assert error<.01,error
        # A direction with a non-vanishing derivative. The scale is fixed
        # by its largest coordinate. Both differences use identical batches.
        ix=ids[:16]
        mask=torch.full(self.shape,.5,device='cuda',requires_grad=True)
        loss=self.objective(ix,mask)
        grad,=torch.autograd.grad(loss,mask)
        assert torch.isfinite(grad).all() and float(grad.abs().max())>0
        direction=grad/grad.abs().max()
        predicted=float((grad*direction).sum())
        with torch.no_grad():
            epsilon=.002
            estimate=float((self.objective(ix,mask+epsilon*direction)-
                           self.objective(ix,mask-epsilon*direction))/(2*epsilon))
        relative=abs(estimate-predicted)/abs(predicted)
        print('gradient',predicted,estimate,relative,flush=True)
        assert relative<.03,relative
        return dict(error=error,changes=switch,predicted=predicted,estimate=estimate,relative=relative)

    def fit(self,seed,mode,pilot):
        shape=self.shape if mode=='binary' else (*self.shape[:2],1)
        rng=torch.Generator().manual_seed(seed)
        scores=(.1*torch.randn(shape,generator=rng)).cuda().requires_grad_()
        opt=torch.optim.Adam([scores],lr=LR,betas=(.9,.98))
        # Use a fresh generator so the minibatches do not depend on shape.
        draw=torch.Generator().manual_seed(10000+seed)
        losses=[]
        for t in range(3 if pilot else STEPS):
            ix=torch.randint(len(self.rows),(BS,),generator=draw,device='cpu').cuda()
            pos=(ix[:,None]*2+torch.arange(2,device='cuda')).flatten()
            opt.zero_grad(set_to_none=True)
            temp=.2**min(1.,t/(SOFT-1))
            m=torch.sigmoid(scores/temp)
            if t>=SOFT and mode=='binary':
                m=m+((scores>0).float()-m).detach()
            loss=self.objective(pos,m)
            loss.backward()
            opt.step()
            losses.append(loss.detach())
            if (t+1)%48==0:
                print('fit',self.account,seed,mode,t+1,float(torch.stack(losses[-48:]).mean()),
                      time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        with torch.no_grad():
            final=(scores>0).float() if mode=='binary' else torch.sigmoid(scores/.2)
            batch=torch.arange(len(self.labels),device='cuda').split(2*BS)
            ids=torch.cat([self.evaluate(x,final).argmax(-1) for x in batch])
            m=final.cpu().numpy()
            payload=np.packbits(m.astype(np.uint8)) if mode=='binary' else m.astype('<f4')
            assert np.isfinite(m).all() and torch.isfinite(torch.stack(losses)).all()
            return dict(account=self.account,seed=seed,mode=mode,shape=list(shape),
                        mask=base64.b64encode(payload.tobytes()).decode(),sha256=digest(m),
                        digits=ids.tolist(),loss=torch.stack(losses).tolist())


def main(key,bs,pilot=False):
    torch.set_float32_matmul_precision('highest')
    torch.backends.cudnn.allow_tf32=False
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model(key)
    s.m.float()
    data=read(key+'_channel_routes_original')
    code=data['cal']['prototypes']
    table=torch.tensor(array(code),device='cuda')
    name=key+'_channel_fit'
    out=dict(key=key,site=SITES[key],meta=dict(s.meta(),dtype='float32',attention='math',tf32=False),
             pairs=training(),bs=bs,steps=STEPS,prototypes=code['sha256'],rate=LR)
    stage=Resume(name+('_pilot' if pilot else ''),out,['channel_fit','channel_fit_plan','channel_plan',
                 '../factor_split/split_plan'])
    with sdpa_kernel(SDPBackend.MATH):
        programs=[Program(s,table,k,bs,pilot) for k in range(2)]
        out['shape']=list(programs[0].shape)
        # Prefix computations are now fixed. Release their GPU storage.
        for layer in s.layers[:SITES[key]]:layer.cpu()
        torch.cuda.empty_cache()
        with training_kernel(s):
            out['checks']=[p.verify() for p in programs]
            out['fits']={}
            for a,seed,mode in specs():
                label=key_for(a,seed,mode)
                def run():return programs[a].fit(seed,mode,pilot)
                if pilot and seed>760:continue
                result=run() if pilot else stage(label,run)
                out['fits'][label]=result
                print(key,label,len(result['digits']),result['loss'][-1],time.ctime(),
                      torch.cuda.max_memory_allocated()/2**30,flush=True)
    if not pilot:archive(name,out)


if __name__=='__main__':main(sys.argv[1],int(sys.argv[2]))
