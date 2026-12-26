"""Run the upper eight blocks using separate, frozen left and right inputs."""
from pathlib import Path
import hashlib,sys,time,os
import torch
import torch.nn.functional as F
from safetensors.torch import load_file,save_file
from plan import DEV,LAYERS,POSITIONS,HEADS,ALL,EMPTY,grid,histories
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT.parent/'circuit'))
from engine import Model,metadata,archive,hooks
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb

class Halt(Exception):pass

def fingerprint(s):
    h=hashlib.sha256(str((metadata(),s.prefix)).encode())
    for name in [ROOT/'upper.py',ROOT/'plan.py',ROOT.parent/'circuit/engine.py']:
        h.update(name.read_bytes())
    return h.hexdigest()

def histories_bank(s,chunk):
    base=grid('background')
    prompt=s.encode(base)
    assert len(base)==27 and set(map(tuple,base))<=set(map(tuple,grid('dev')))
    out={}
    for n in range(4):
        suffix=torch.tensor(histories(n),device='cuda',dtype=torch.long)
        collected=[]
        for i in range(0,len(suffix),chunk):
            sel=suffix[i:i+chunk]
            x=torch.cat([prompt.repeat(len(sel),1),sel.repeat_interleave(len(base),0)],1)
            def before(m,a):
                y=a[0][:,-1].view(len(sel),len(base),-1).float().mean(1).bfloat16()
                collected.append(y)
                raise Halt
            with hooks()as add:
                add(s.layers[16],before,pre=True)
                try:s.m.model(x,use_cache=False)
                except Halt:pass
        y=torch.cat(collected)
        assert y.size(0)==10**n
        out['history'+str(n)]=y
        out['token'+str(n)]=y.float().view(-1,10 if n else 1,y.size(-1)).mean(0).bfloat16()
    return out

def raw_cache(s,x):
    cache=s.m.model(x,use_cache=True).past_key_values
    return torch.stack([torch.stack([cache.layers[i].keys,cache.layers[i].values]) for i in LAYERS])
    # layer, K/V, batch, group, time, coordinate

def inputs_bank(s):
    facts=grid('dev')
    x=s.encode(facts)[:,:-1]
    assert len(facts)==261
    b=raw_cache(s,x).float()
    # layer, K/V, group, time, coordinate
    fixed=b.mean(2)
    r=b[:,:,:,:,-1].unflatten(2,(-1,9)).mean(2)
    # Use only prefixes. No token in the last equation identifies the operation.
    lefts=torch.tensor([s.template+[15+n//10,15+n%10]for n in range(10,100)],device='cuda')
    assert lefts.size(1)==x.size(1)-2
    z=raw_cache(s,lefts)[:,:,:,:,-2:].float()
    t,u=z.unflatten(2,(9,10)).unbind(-2)
    assert torch.equal(t,t[:,:,:,:1].expand_as(t))
    t=t[:,:,:,0]
    avg=u[:,:,[a-1 for a in DEV]].mean(2,keepdim=True)
    add=(u.sum(3,keepdim=True)-u)/9+avg-(avg.sum(3,keepdim=True)-avg)/9
    return {k:v.contiguous().bfloat16() for k,v in {
      'base':fixed,'T':t,'R':r,'pair':u.flatten(2,3),'digit':avg.expand_as(u).flatten(2,3),
      'add':add.flatten(2,3)}.items()}

def prepare(s,chunk=5):
    folder=os.getenv('UPPER_CACHE')
    if folder:
        path=Path(folder)/(fingerprint(s)+'.safetensors')
        if path.exists():return load_file(path,device='cuda')
    b=inputs_bank(s)
    b.update(histories_bank(s,chunk))
    if folder:
        path.parent.mkdir(exist_ok=True,parents=True)
        tmp=path.with_suffix('.part'+str(os.getpid()))
        save_file({k:v.clone().contiguous() for k,v in b.items()},str(tmp))
        tmp.replace(path)
    return b

class Upper:
    """Single-token recurrence with frozen caches before '=' and live answer state."""
    def __init__(self,s,bank):
        self.model=s
        self.bank=bank
        self.e=bank['base'].size(-2)
        assert self.e==len(s.template)+4
        self.group=torch.arange(14,device='cuda')//7
        self.rope=s.m.model.rotary_emb(bank['history0'],torch.arange(self.e,self.e+4,device='cuda')[None])
        self.sel={}
    def index(self,items):
        key=tuple(items)
        if key not in self.sel:self.sel[key]=torch.tensor(key,device='cuda',dtype=torch.long)
        return self.sel[key]
    def prefix(self,rows,inputs,lookup,kind):
        """An immutable K/V cache per layer. Share unchanged arrays across positions."""
        left,mult=rows.T
        ix=(left//10-1,left-10,mult-1)
        out=[]
        for a,i in enumerate(LAYERS):
            b=self.bank['base'][a]
            heads=inputs.get(i,EMPTY)
            h=b.index_select(1,self.group)[:,None].expand(-1,len(left),-1,-1,-1)
            if heads!=EMPTY:
                h=h.clone()
                for j,(pos,table,active)in enumerate(zip(POSITIONS,('T',lookup,'R'),heads)):
                    if not active:continue
                    sel=self.index(active)
                    groups=self.group.index_select(0,sel)
                    values=self.bank[table][a].index_select(1,ix[j]).index_select(2,groups)
                    for k,q in enumerate('kv'):
                        if q in kind:h[k,:,sel,pos,:]=values[k]
            out.append(h)
        return out

    def query(self,rows,step,history,slots):
        if step==0:return self.bank[slots+'0'].expand(len(rows),-1)
        index=(history%10 if slots=='token' else history)
        return self.bank[slots+str(step)].index_select(0,index)
    def read(self,x):
        model=self.model.m
        return model.lm_head(model.model.norm(x)).argmax(-1)
    def run(self,rows,inputs,lookup='pair',slots='history',kind='kv',exact=None,
            receive=None,mlps=LAYERS,observe=None,force=None):
        # Native caches are reserved for a numerical validation pass.
        if exact is not None:
            assert not inputs and receive is None and mlps==LAYERS
            prefix,pre=exact
        else:prefix=self.prefix(rows,inputs,lookup,kind)
        past=[[]for _ in LAYERS]
        out=[]
        index=torch.zeros(rows.size(0),device='cuda',dtype=torch.long)
        for step in range(4):
            x=pre[:,step] if exact is not None else self.query(rows,step,index,slots)
            x=x.contiguous()
            rope=[v[:,step:step+1]for v in self.rope]
            for j,i in enumerate(LAYERS):
                layer=self.model.layers[i]
                a=layer.self_attn
                y=layer.input_layernorm(x)
                def make(f):return f(y).unflatten(-1,(-1,64)).unsqueeze(2)
                q,k,v=make(a.q_proj),make(a.k_proj),make(a.v_proj)
                q,k=apply_rotary_pos_emb(q,k,*rope)
                new=torch.stack([k,v]).index_select(2,self.group)
                past[j].append(new)
                p=torch.cat([prefix[j]]+past[j],dim=-2)
                if observe is not None:observe('kv',i,step,new)
                if receive is not None:p=receive('kv',i,step,p)
                h=F.scaled_dot_product_attention(q,p[0],p[1],scale=a.scaling).squeeze(2)
                if observe is not None:observe('a',i,step,h)
                if receive is not None:h=receive('a',i,step,h)
                x=x+a.o_proj(h.flatten(1))
                z=layer.mlp(layer.post_attention_layernorm(x))
                if observe is not None:observe('m',i,step,z)
                if receive is not None:z=receive('m',i,step,z)
                if i in mlps:x=x+z
            token=self.read(x)
            out.append(token)
            prev=token if force is None else force[:,step]
            # After an invalid token or a newline the score is already final.
            digit=torch.where((prev>=15)&(prev<=24),prev-15,0)
            index=index*10+digit
        return torch.stack(out,1)
    def native(self,facts):
        s=self.model
        x=s.encode(facts)
        assert x.size(1)==self.e+1
        old=s.m.model(x[:,:-1],use_cache=True).past_key_values
        prefix=[]
        for i in LAYERS:
            g=old.layers[i]
            prefix.append(torch.stack([g.keys,g.values]).index_select(2,self.group))
        def save(m,a):history.append(a[0][:,-1].clone())
        history=[]
        y=x[:,-1:]
        seq=[]
        with hooks()as add:
            add(s.layers[16],save,pre=True)
            for _ in range(4):
                z=s.m(y,past_key_values=old,use_cache=True,logits_to_keep=1)
                y=z.logits[:,-1].argmax(-1,keepdim=True)
                seq.append(y)
        native=torch.cat(seq,1)
        rows=torch.tensor(facts,device='cuda')
        predicted=self.run(rows,{},exact=(prefix,torch.stack(history,dim=1)))
        return native,predicted
