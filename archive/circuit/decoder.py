"""Decode products from separate digit lookups, replacing every upstream residual with constants.

For equal and three subsequent steps, the constants are computed from freely
generated development continuations. The parallel variant does not receive
generated tokens, reference states or answer lengths at evaluation.
"""
import sys
import gzip,json
import torch
from torch.nn import functional as F
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
from engine import Model, ROOT, Batch, metadata, archive, PAIR, ALL
from detached import DEV_GRID,TEST_GRID, Detached,digit_ids,LAYERS,FOUR,OFFSETS,DATA

DEFAULT_HEADS=(ALL,ALL,PAIR)
DECODE_HEADS=((11,),(10,11),PAIR)
LATE=(0,4,6)
SLOTS=4

def summarize(model,grid,teacher=None):
    """Estimate query-specific constant terms. No use of product labels."""
    b=Batch(model,grid)
    rows={}
    def capture(batch,add):
        def save(k,x):
            rows.setdefault(k,[]).append(x.float())
        def attention(batch,weights,h,cache):
            pos=[batch.r+x for x in OFFSETS]
            save('alpha',weights[:,:,pos])
        batch.value_edge(add,None,collect=attention)
        add(b.layers[16].post_attention_layernorm,lambda m,a:save('initial',a[0][:,-1]),pre=True)
        for i in LAYERS:
            add(b.layers[i].self_attn.o_proj,lambda m,a,h,i=i:save('a'+str(i),a[0][:,-1]))
            add(b.layers[i].mlp,lambda m,a,h,i=i:save('m'+str(i),h[:,-1]))
            if i==20:add(b.layers[i].mlp.down_proj,lambda m,a:save('z',a[0][:,-1]),pre=True)
    tokens=b.run(capture,steps=SLOTS,teacher=teacher)
    e=b.r+1
    cache={i:tuple(x[:,:,:e].float().mean(0).bfloat16() for x in [b.past.layers[i].keys,b.past.layers[i].values]) for i in LAYERS if i>16}
    return {k:torch.stack(v,1) for k,v in rows.items()},cache,tokens

class Decoder(Detached):
    def __init__(self,model,grid=DEV_GRID):
        super().__init__(model,grid)
        rows,self.cache,self.prefix=summarize(model,grid)
        self.static={k:v.mean(0) for k,v in rows.items()}
        self.length=self.cache[17][0].shape[1]
        self.rope=model.m.model.rotary_emb(self.const['initial'].bfloat16(),
                                torch.arange(self.length,self.length+SLOTS,device='cuda')[None,:])
        self.token=None
        self.act=torch.einsum('dphk,ohk->dpho',self.value,self.wo)

    def read(self,x):
        # Different slots vote independently over the entire vocabulary.
        return self.readout(x.flatten(0,1)).view(x.shape[:2])

    def attend(self,i,x,heads,baseline):
        layer=self.model.layers[i]
        a=layer.self_attn
        if heads==():return a.o_proj(baseline.to(x.dtype))
        g=layer.input_layernorm(x)
        n,t,d=x.shape
        def project(p):
            return p(g).view(n,t,-1,64).transpose(1,2)
        q,k,v=map(project,[a.q_proj,a.k_proj,a.v_proj])
        cos,sin=self.rope
        q,k=apply_rotary_pos_emb(q,k,cos[:,:t],sin[:,:t])
        def join(key,a):
            constant=self.cache[i][key][None].expand(n,-1,-1,-1)
            return torch.cat([constant,a],2).index_select(1,self.group)
        mask=torch.ones(t,t+self.length,device=x.device,dtype=torch.bool).tril(self.length)
        h=F.scaled_dot_product_attention(q,join(0,k),join(1,v),attn_mask=mask,scale=a.scaling)
        h=h.transpose(1,2)
        if heads!=ALL:
            mixed=baseline.to(x.dtype).clone().view(n,t,14,64)
            mixed[:,:,list(heads)]=h[:,:,list(heads)]
            h=mixed
        return a.o_proj(h.reshape(n,t,d))

    def generate_hidden(self,digits,reads=DEFAULT_HEADS,attention=None,mlps=LAYERS,constants=None,units=None):
        # Infer all slots. Earlier ones cannot attend to later slots.
        n=len(digits)
        fixed=constants if constants is not None else {k:v[None].expand(n,*v.shape) for k,v in self.static.items()}
        x=fixed['initial'].clone()
        for pos,heads in enumerate(reads):
            if not heads:continue
            h=list(heads)
            writes=self.act[:,pos,h].index_select(0,digits[:,pos])
            x+=fixed['alpha'][:,:,h,pos]@writes
        x=x.bfloat16()
        if attention is None:attention={}
        for i in LAYERS:
            layer=self.model.layers[i]
            if i>16:x=x+self.attend(i,x,attention.get(i,()),fixed['a'+str(i)])
            if i not in mlps:y=fixed['m'+str(i)].to(x.dtype)
            elif i==20 and units is not None:
                a=layer.post_attention_layernorm(x)
                z=layer.mlp.act_fn(layer.mlp.gate_proj(a))*layer.mlp.up_proj(a)
                base=fixed['z'].to(x.dtype).clone()
                base[:,:,units]=z[:,:,units]
                y=layer.mlp.down_proj(base)
            else:y=layer.mlp(layer.post_attention_layernorm(x))
            x=x+y
        return x

    def run(self,digits,**kw):
        return self.read(self.generate_hidden(digits,**kw))

def display(key,y,facts):
    truth=torch.tensor([[15+int(x) for x in str(n*b).zfill(3)]+[198] for n,b in facts],device='cuda')
    check=torch.tensor([n*b>=100 for n,b in facts],device='cuda')
    ok=(y==truth)[check]
    print(key,len(ok),ok.sum(0).tolist(),int(ok.all(1).sum()))

@torch.inference_mode()
def pilot():
    s=Model()
    f=Decoder(s)
    x=digit_ids(DEV_GRID)
    for h in [DEFAULT_HEADS,FOUR,DECODE_HEADS,(ALL,ALL,ALL)]:
        for a in [{},{22:LATE},{22:ALL},{i:ALL for i in LAYERS if i>16}]:
            y=f.run(x,reads=h,attention=a)
            display((h[0]==ALL,h[1]==ALL,h[2]==ALL,len(h[1]),len(a),len(a.get(22,()))),y,DEV_GRID)
def forced(decoder):
    # Force every possible leading digit on each development prompt. Hence
    # changing this digit cannot select a different n,d distribution.
    out={}
    for d in range(10):
        teacher=torch.full((len(DEV_GRID),4),15+d,device='cuda')
        rows,_,_=summarize(decoder.model,DEV_GRID,teacher)
        for k,v in rows.items():out.setdefault(k,[]).append(v[:,1].mean(0))
    return {k:torch.stack(v) for k,v in out.items()}

def condition(decoder,token,constants,which=None):
    # Only the query that predicts the second digit is changed. Non-digit
    # outcomes preserve the ordinary marginal constants.
    n=len(token)
    out={}
    for k,v in decoder.static.items():
        x=v[None].expand(n,*v.shape).clone()
        valid=(token>=15)&(token<25)
        if which is None or k in which:x[valid,1]=constants[k][token[valid]-15]
        out[k]=x
    return out

def read_conditioned(decoder,digits,bank,which=None,**kw):
    first=decoder.readout(decoder.generate_hidden(digits,**kw)[:,0])
    const=condition(decoder,first,bank,which)
    ans=decoder.run(digits,constants=const,**kw)
    assert torch.equal(ans[:,0],first)
    return ans

@torch.inference_mode()
def pilot_condition():
    s=Model()
    f=Decoder(s)
    bank=forced(f)
    digits=digit_ids(DEV_GRID)
    for h in [DEFAULT_HEADS,DECODE_HEADS]:
        for a in [{},{22:LATE},{22:ALL},{i:ALL for i in LAYERS if i>16}]:
            for what in [None,['initial'],['initial','alpha']]:
                pred=read_conditioned(f,digits,bank,what,reads=h,attention=a)
                display((h==DEFAULT_HEADS,len(a),len(a.get(22,())),what),pred,DEV_GRID)

def unit_table(s):
    from units import U_HEADS,independent
    results={}
    u,r=independent(s)
    for j in [-1,0,1,2,3,4]:
        # j=-1 reproduces the original in-domain screen. Every other run omits
        # the two evaluation units in constant estimation, including the
        # prefix distribution generating the third-position means.
        f=Decoder(s,[a for a in DEV_GRID if a[0]%5!=j])
        pairs=[(x,d) for x in range(10) for d in range(1,10) if j==-1 or x%5==j]
        digits=digit_ids([(10+x,d) for x,d in pairs])
        if j>=0:
            f.table[:,1]=u
            # Use exactly the same per-fold bank as the intact-model test.
            # Split-cache and full-prompt kernels can differ slightly in bf16.
            discrepancy=(r[j]-f.table[1:,2]).norm()/r[j].norm()
            print("cross-cache relative difference",j,float(discrepancy))
            f.table[1:,2]=r[j]
            dev=f.table-f.const['v'].transpose(0,1)[None]
            f.act=torch.einsum('dphk,ohk->dpho',dev.index_select(2,f.group),f.wo)
        def record(k,l=U_HEADS,h=PAIR,mlps=LAYERS):
            y=f.readout(f.generate_hidden(digits,reads=((),l,h),mlps=mlps)[:,2])
            results[str(j)]['prediction'][k]=y.tolist()
        results[str(j)]=dict(pairs=pairs,prediction={})
        for h in [(7,),(8,),PAIR,ALL,()]:
            for l in [(11,),(10,),(10,11),(0,11),U_HEADS,(0,8,10,11),ALL,()]:
                label=lambda hs:('_'.join(map(str,hs)) if hs!=ALL else 'all') or 'none'
                record('U'+label(l)+'_R'+label(h),l,h)
        record('main')
        record('minimal',(11,),(7,))
        record('only20',mlps=(20,))
        record('stack21',mlps=tuple(range(16,22)))
        for i in LAYERS:record('without_m'+str(i),mlps=[l for l in LAYERS if l!=i])
    archive(DATA/'unit_table.json.gz',dict(meta=metadata(),folds=results))

@torch.inference_mode()
def evaluate():
    model=Model()
    unit_table(model)
    f=Decoder(model)
    bank=forced(f)
    out=dict(meta=metadata(),training=DEV_GRID,test=TEST_GRID,ids={},alpha=f.static['alpha'].tolist(),
             training_prefix=f.prefix.tolist())
    several=((11,),(0,8,10,11),PAIR)
    downstream={i:ALL for i in LAYERS if i>16}
    for split,facts in [('dev',DEV_GRID),('test',TEST_GRID)]:
        x=digit_ids(facts)
        results=out['ids'][split]={}
        def record(k,y):
            results[k]=y.tolist()
            display(split+' '+k,y,facts)
        for name,h in [('unpruned',DEFAULT_HEADS),('five',DECODE_HEADS),('seven',several),('all', (ALL,ALL,ALL))]:
            for title,a in [('mlp',{}),('lag',{22:LATE}),('a22',{22:ALL}),('stack',downstream)]:
                key=name+'_'+title
                record(key+'_parallel',f.run(x,reads=h,attention=a))
                record(key,read_conditioned(f,x,bank,['initial'],reads=h,attention=a))
                if name=='unpruned':
                    record(key+'_all',read_conditioned(f,x,bank,reads=h,attention=a))
                    record(key+'_alpha',read_conditioned(f,x,bank,['initial','alpha'],reads=h,attention=a))
        for name,reads in [('no7',(ALL,ALL,(8,))),('no8',(ALL,ALL,(7,))),('no_right',(ALL,ALL,()))]:
            record(name,read_conditioned(f,x,bank,['initial'],reads=reads,attention=downstream))
        for i in LAYERS:
            record('no_m'+str(i),read_conditioned(f,x,bank,['initial'],attention=downstream,
                                                   mlps=[l for l in LAYERS if l!=i]))
            if i>16:
                record('no_a'+str(i),read_conditioned(f,x,bank,['initial'],attention={l:ALL for l in downstream if l!=i}))
    archive(DATA/'decoder.json.gz',out)

if __name__=='__main__':
    if 'pilot' in sys.argv:pilot()
    elif 'pilot_condition' in sys.argv:pilot_condition()
    else:evaluate()
