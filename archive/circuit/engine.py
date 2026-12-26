"""Intervene in Qwen2.5-0.5B. No weight updates and no changes to the model library."""
from contextlib import contextmanager
import gzip
import json
import sys
from pathlib import Path
import re
import torch
from transformers.models.qwen2.modeling_qwen2 import rotate_half
import transformers

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'extension'))
from models import load, REVISIONS
from study import PREFIX

MODEL='Qwen/Qwen2.5-0.5B'
PAIR=(7,8)
ALL=tuple(range(14))
DEFAULT=PREFIX['*']
DTYPE=torch.bfloat16

def archive(path,obj):
    """Write the raw integer token arrays with a deterministic gzip header."""
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp')
    raw=json.dumps(obj,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()
    tmp.write_bytes(gzip.compress(raw,compresslevel=5,mtime=0))
    tmp.replace(path)

def metadata():
    return dict(model=MODEL,revision=REVISIONS[MODEL],torch=torch.__version__,
                transformers=transformers.__version__,device=torch.cuda.get_device_name(),
                dtype=str(DTYPE))

class Model:
    def __init__(self,prefix=DEFAULT,operator='*'):
        self.t,self.m=load(MODEL)
        self.prefix=prefix
        self.operator=operator
        self.layers=self.m.model.layers
        c=self.m.config
        assert (len(self.layers),c.hidden_size,c.num_attention_heads,c.num_key_value_heads)==(24,896,14,2)
        assert self.m.dtype==DTYPE and c._attn_implementation=='sdpa'
        self.digits=self.t.encode('0123456789',add_special_tokens=False)
        assert self.digits==list(range(15,25))
        assert self.t.encode('\n',add_special_tokens=False)==[198]
        self.template=self.t.encode(prefix,add_special_tokens=False)
        self.sep=self.t.encode(operator,add_special_tokens=False)
        self.end=self.t.encode('=',add_special_tokens=False)
        assert len(self.sep)==len(self.end)==1
        self.validated=set()
    def encode(self, facts):
        def ids(a,b):
            row=self.template+[self.digits[int(z)] for z in str(a)]+self.sep+[self.digits[b]]+self.end
            if (a,b) not in self.validated:
                assert self.t.encode(f'{self.prefix}{a}{self.operator}{b}=',add_special_tokens=False)==row
                self.validated.add((a,b))
            return row
        return torch.tensor([ids(*f) for f in facts],device='cuda')
    def bank(self,facts):
        """States at the multiplier R and equals E of undisturbed prompts."""
        x=self.encode(facts)
        state={}
        with hooks() as add:
            def store(k,x):
                state[k]=x[:,-2:].detach().clone()
            for i in [14,15,16,17]:
                add(self.layers[i],lambda m,a,h,i=i:store(str(i),h))
            add(self.layers[16].post_attention_layernorm,lambda m,a:store('A',a[0]),pre=True)
            add(self.layers[16].self_attn.v_proj,lambda m,a,h:store('v',h))
            add(self.layers[16].self_attn.k_proj,lambda m,a,h:store('k',h))
            self.m.model(x,use_cache=False)
        return state
    def rhs_values(self,state):
        l=self.layers[16]
        return l.self_attn.v_proj(l.input_layernorm(state[:,0])).view(-1,2,64)

@contextmanager
def hooks():
    handles=[]
    def add(module,fn,pre=False,**kw):
        f=module.register_forward_pre_hook if pre else module.register_forward_hook
        handles.append(f(fn,**kw))
    try: yield add
    finally:
        for h in handles:h.remove()

def idx(states,indices):
    ix=torch.tensor(indices,device='cuda')
    return {k:v.index_select(0,ix) for k,v in states.items()}

def diff(donor,base):
    return {k:v.float()-base[k].float() for k,v in donor.items()}

def plus(x,delta):
    return (x.float()+delta).to(x.dtype)

def mask_positions(delta,which):
    if which=='RE':return delta
    z=delta.clone()
    z[:,1 if which=='R' else 0]=0
    return z

def row_values(bank):
    return bank['v'][:,0].view(-1,2,64)

class Batch:
    """Cache only the prefix before R. The actual input ends in R, E.

    Cursor 0 is prefill (R and E), cursor 1 reads the first generated digit,
    etc. A value edge edit changes selected destinations only, never the
    shared group KV tensor. The logits use the full vocabulary.
    """
    def __init__(self,model,facts):
        self.model=model
        self.layers=model.layers
        self.facts=facts
        x=model.encode(facts)
        self.r=x.size(1)-2
        self.suffix=x[:,-2:]
        self.past=model.m.model(x[:,:-2],use_cache=True).past_key_values
        self.n=len(facts)
        self.i=0
        self.aux={}
        self.group=torch.arange(14,device='cuda')//7
    def intervene(self,add,site,delta):
        if self.i!=0:return
        if site=='A':
            # In this architecture the residual skips the post-attention norm.
            # Adding there also requires changing the residual branch. A
            # replacement layer forward is avoided by adding the same change
            # to the block output via the residual, matching bf16 addition order.
            l=self.layers[16]
            box={}
            def before(m,a):
                box['sum']=plus(a[0],delta)
                return (box['sum'],)
            def mlp(m,a,h):
                box['mlp']=h
            add(l.post_attention_layernorm,before,pre=True)
            add(l.mlp,mlp)
            add(l,lambda m,a,h:box['sum']+box['mlp'])
        else:add(self.layers[int(site)],lambda m,a,h:plus(h,delta))

    def value_edge(self,add,values,heads=PAIR,when='all',layer=16,collect=None,offset=0):
        """Change alpha(q,R)*V_R using the current RoPE query and cached keys.

        The deltas are accumulated in float32, then rounded once to the model
        dtype before o_proj. Only queries at E and/or later are changed.
        """
        if (when=='E' and self.i>0) or (when=='later' and self.i==0):return
        if isinstance(when,int) and self.i!=when:return
        module=self.layers[layer].self_attn
        box={}
        def entry(m,a,kw):
            box['rope']=kw['position_embeddings']
        def query(m,a,h):
            cos,sin=box['rope']
            q=h.view(self.n,-1,14,64).transpose(1,2)
            box['q']=q*cos[:,None]+rotate_half(q)*sin[:,None]
        def adjust(m,a):
            h=a[0]
            cache=self.past.layers[layer]
            # Use only the final query of this step. On prefill this is E.
            q=box['q'][:,:,-1:].float()
            k=cache.keys.index_select(1,self.group).float()
            weights=((q@k.transpose(-1,-2))*module.scaling).softmax(-1).squeeze(2)
            if collect is not None:
                collect(self,weights,h[:,-1].view(-1,14,64),cache)
            if values is None:return
            v=cache.values[:,:,self.r+offset]
            z=values(self,v) if callable(values) else values
            dv=(z.float()-v.float()).index_select(1,self.group)
            term=weights[:,:,self.r+offset,None]*dv
            out=h.clone()
            rows=out[:,-1].view(self.n,14,64)
            sel=list(heads)
            rows[:,sel]=plus(rows[:,sel],term[:,sel])
            return (out,)
        add(module,entry,pre=True,with_kwargs=True)
        add(module.q_proj,query)
        add(module.o_proj,adjust,pre=True)

    def step(self,x,configure):
        with hooks() as add:
            if configure: configure(self,add)
            out=self.model.m(x,past_key_values=self.past,use_cache=True,logits_to_keep=1)
        assert out.past_key_values is self.past
        return out.logits[:,-1]

    def run(self,configure=None,steps=5,teacher=None,log=False):
        self.past.crop(self.r)
        self.aux={}
        x=self.suffix
        outputs=[]
        margins=[]
        for i in range(steps):
            self.i=i
            scores=self.step(x,configure)
            outputs.append(scores.argmax(-1))
            if log:margins.append(scores[:,15:25].float().clone())
            x=outputs[-1][:,None] if teacher is None else teacher[:,i:i+1]
        ids=torch.stack(outputs,1)
        return (ids,torch.stack(margins,1)) if log else ids

def edit(site=None,delta=None,values=None,heads=PAIR,when='all',extra=None):
    def configure(b,add):
        if site is not None:b.intervene(add,site,delta)
        if values is not None:b.value_edge(add,values,heads,when)
        if extra is not None:extra(b,add)
    return configure
