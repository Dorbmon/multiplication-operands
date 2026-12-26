"""Stream an original batch and many edits through the same frozen blocks.

The reference batch contains the recipient with the candidate answer, the
source with the candidate answer, and the recipient with its original answer.
All edits branch from the first stream. A hook after each native block steps
the active counterfactuals through that same block, with its real masks,
position embeddings, attention, recurrence and normalization.
"""
from collections import defaultdict
from contextlib import contextmanager
from functools import partial
import sys
import time
import torch
from runtime import Model,archive,read
from panel import sample

from plans import scan
@contextmanager
def hooks():
    handles=[]
    def install(m,fn,pre=False,kw=False):
        f=m.register_forward_pre_hook if pre else m.register_forward_hook
        handles.append(f(fn,with_kwargs=kw))
    try:yield install
    finally:
        for obj in handles:obj.remove()

class Sweep:
    """One independent causal pass for every requested intervention."""
    def __init__(self,model,plans,cap=216):
        self.s=model
        self.plans=plans
        self.cap=cap
        self.by_layer=defaultdict(dict)
        self.starts={name:min(e.where for e in row) for name,row in plans.items()}
        for name,row in plans.items():
            for e in row:self.by_layer[e.where].setdefault(name,[]).append(e)
        self.r=model.r
        self.e=model.e
        self.heads=[]
        self.sizes=[]
        for layer in model.layers:
            if hasattr(layer,'linear_attn'):
                h=layer.linear_attn.num_v_heads
                dim=layer.linear_attn.head_v_dim
            else:
                dim=layer.self_attn.head_dim
                h=layer.self_attn.o_proj.in_features//dim
            self.heads.append(h)
            self.sizes.append(dim)

    def regroup(self,x):
        return x.unflatten(0,(-1,self.n))

    def modify_v(self,v):
        # v starts with batch, sequence. Last axes may be grouped or flat.
        if self.current is None:
            self.saved['v']=self.regroup(v)[:,:,self.r].clone()
            return v
        upd=self.ops['v']
        if not upd:return v
        out=v.clone()
        z=self.regroup(out)
        for j,e in upd:
            z[j,:,self.r]=self.saved['v'][e.src]
        return out

    def value_hook(self,m,a,h):
        return self.modify_v(h)

    def out_hook(self,m,a):
        h=a[0]
        if self.current is None:
            self.saved['heads']=self.regroup(h)[0].clone()
            return
        if not self.ops['v']:return
        for j,e in self.ops['v']:
            if e.heads is None and e.when=='all':continue
            # An isolated single-block read. The unedited sibling is the
            # exact comparison before the output projection in this block.
            assert self.starts[self.current[j]]==self.layer
            z=self.regroup(h)
            if e.heads is None:
                sl=slice(self.e,None) if e.when=='later' else slice(self.e,self.e+1)
            else:sl=slice(self.e,None)
            original=self.saved['heads']
            if e.when=='E':z[j,:,self.e+1:]=original[:,self.e+1:]
            if e.when=='later':z[j,:,self.e]=original[:,self.e]
            if e.heads is not None:
                dim=self.sizes[self.layer]
                idx=[k for k in range(self.heads[self.layer]) if k not in e.heads]
                dest=z[j].unflatten(-1,(-1,dim))
                dest[:,sl,idx]=original.unflatten(-1,(-1,dim))[:,sl,idx]
        return (h,)

    def mlp_hook(self,m,a,h):
        if self.current is None:
            self.saved['mlp']=self.regroup(h).clone()
            return
        for j,e in self.ops['swap']:
            self.regroup(h)[j,:,self.e]=self.saved['mlp'][e.src,:,self.e]
        for j,e in self.ops['block']:
            self.regroup(h)[j,:,self.e:]=self.saved['mlp'][0,:,self.e:]
        return h

    def layer_input(self,i,m,args,kw):
        self.current=None
        self.saved={}
        self.layer=i

    def layer_end(self,i,m,args,kw,h):
        new=[name for name,first in self.starts.items() if first==i]
        self.active+=new
        x=self.regroup(args[0])
        # All reference rows are an ordinary forward through the real model.
        # At this point h and x have not been manipulated by a single edit.
        if not self.active:return
        for nm in new:self.state[nm]=x[0]
        caches=kw.get('shared_kv_states')
        if caches is not None:
            # The 12B release stores K/V at the last layer of each type
            # even though there is no consumer. Keep these writes local.
            assert not self.s.c.num_kv_shared_layers
            assert not m.self_attn.is_kv_shared_layer
            kw=dict(kw,shared_kv_states={})
        def regroup_arg(t,jobs):
            if isinstance(t,torch.Tensor):
                if t.shape[0]==1:return t
                assert t.shape[0]==len(self.inputs),t.shape
                return t[:self.n].repeat(jobs,*([1]*(t.ndim-1)))
            if isinstance(t,tuple):return tuple(regroup_arg(v,jobs) for v in t)
            if isinstance(t,dict):return {k:regroup_arg(v,jobs) for k,v in t.items()}
            return t
        block=self.by_layer[i]
        size=len(self.inputs)//self.n
        assert size*self.n<=self.cap
        for off in range(0,len(self.active),size):
            chosen=self.active[off:off+size]
            self.current=chosen
            self.ops=defaultdict(list)
            X=torch.stack([self.state[k] for k in chosen])
            for j,k in enumerate(chosen):
                for e in block.get(k,[]):
                    self.ops[e.kind].append((j,e))
                    if e.kind in ('R','temp'):X[j,:,self.r]=x[e.src,:,self.r]
                    if e.kind=='RE':X[j,:,self.r:self.e+1]=x[e.src,:,self.r:self.e+1]
                    if e.kind=='E':X[j,:,self.e]=x[e.src,:,self.e]
            # Keep batch dimensions identical to the reference forward even
            # for the last group. This removes layout-dependent bf16 effects.
            if len(chosen)<size:
                X=torch.cat([X,x[:size-len(chosen)]])
            kwargs=regroup_arg(kw,size)
            # Calling forward directly avoids recursion into this outer hook.
            result=self.regroup(m.forward(X.flatten(0,1),**kwargs))
            clean=self.regroup(h)[0]
            for j,e in self.ops['v']+self.ops['temp']:
                result[j,:,self.r]=clean[:,self.r]
            for j,e in self.ops['postRE']:result[j,:,self.r:self.e+1]=self.regroup(h)[e.src,:,self.r:self.e+1]
            for j,e in self.ops['reset']:result[j,:,self.r]=clean[:,self.r]
            for j,k in enumerate(chosen):self.state[k]=result[j].clone()
        self.current=None

    @contextmanager
    def patched(self):
        with hooks() as add:
            # Intercept the actual value input of the gated update after
            # convolution. This global is restored before returning, including
            # on exceptions. Each replay process is single threaded in Python.
            intercepted={}
            for i,l in enumerate(self.s.layers):
                add(l,partial(self.layer_input,i),pre=True,kw=True)
                add(l,partial(self.layer_end,i),kw=True)
                if hasattr(l,'linear_attn'):
                    g=l.linear_attn
                    module=sys.modules[type(g).__module__]
                    if module not in intercepted:intercepted[module]=module.torch_chunk_gated_delta_rule
                    proj=g.out_proj
                else:
                    att=l.self_attn
                    hook=att.v_norm if hasattr(att,'v_norm') else att.v_proj
                    add(hook,self.value_hook)
                    proj=att.o_proj
                add(proj,self.out_hook,pre=True)
                add(l.mlp,self.mlp_hook)
            def replace(fn):
                def wrapper(q,k,v,*args,**kw):
                    return fn(q,k,self.modify_v(v),*args,**kw)
                return wrapper
            try:
                for module,fn in intercepted.items():module.torch_chunk_gated_delta_rule=replace(fn)
                yield
            finally:
                for module,fn in intercepted.items():module.torch_chunk_gated_delta_rule=fn

    def logits(self,h):
        z=self.s.m.lm_head(h)
        cap=getattr(self.s.c,'final_logit_softcapping',None)
        if cap is not None:z=torch.tanh(z/cap)*cap
        return z

    def score(self,h):
        out=[]
        for block in h.split(80):
            if self.s.key=='q4':block=block.contiguous()
            raw=self.logits(block)
            best=raw.argmax(-1)
            digits=raw[:,getattr(self,'scored_query',0),self.s.digits].float()
            out.append((best,digits))
        return [torch.cat(q).tolist() for q in zip(*out)]

    def run(self,pairs,extra=None):
        self.n=len(pairs)
        self.active=[]
        self.state={}
        s=self.s
        original=[(n,b) for n,b,d in pairs]
        changed=[(n,d) for n,b,d in pairs]
        goal=[n*d for n,b,d in pairs]
        base=[n*b for n,b,d in pairs]
        tensors={'reference':s.batch(original,goal),'target':s.batch(changed,goal),'clean':s.batch(original,base)}
        if extra is not None:tensors.update(extra)
        self.inputs=torch.cat(list(tensors.values()))
        with self.patched():native=s.m.model(self.inputs,use_cache=False).last_hidden_state
        hidden=dict(zip(tensors,self.regroup(native)[:,:,s.e:]))
        if s.key=='q4':
            # The final hyper-connection contains two dense projections. Run
            # the same matrix dimensions as the reference to avoid the drift
            # observed in a tiny random-weights plumbing check.
            names=list(self.plans)
            size=len(tensors)
            for j in range(0,len(names),size):
                rows=names[j:j+size]
                full=rows+[rows[0]]*(size-len(rows))
                x=torch.cat([self.state[name] for name in full])
                z=self.regroup(s.m.model.hyper_connection_mixer(x))
                for i,name in enumerate(rows):
                    hidden[name]=z[i,:,s.e:].clone()
        else:
            for name in self.plans:hidden[name]=s.m.model.norm(self.state[name][:,s.e:])
        self.state={}
        return {k:self.score(h) for k,h in hidden.items()}

def perform(model,pairs,plans,bs=54,cap=216,callback=None,engine=Sweep):
    tracker=engine(model,plans,cap)
    out=dict(meta=model.meta(),pairs=pairs,heads=tracker.heads,dims=tracker.sizes,
             plans={k:[vars(e) for e in v] for k,v in plans.items()},ids={},digit_logits={})
    for j in range(0,len(pairs),bs):
        part=pairs[j:j+bs]
        result=tracker.run(part,callback(part) if callback else None)
        for k,(tokens,logits) in result.items():
            out['ids'].setdefault(k,[]).extend(tokens)
            out['digit_logits'].setdefault(k,[]).extend(logits)
        print('finished',j,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    return out

@torch.inference_mode()
def run(key,mode):
    s=Model(key)
    L=len(s.layers)
    if mode in ('dev','pilot'):
        cases=sample('dev')
        if mode=='pilot':cases=cases[:4]
        out=perform(s,cases,scan(L))
        archive(key+'_'+mode,out)

if __name__=='__main__':run(*sys.argv[1:])
