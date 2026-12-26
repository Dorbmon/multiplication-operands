"""Measure local departures from additivity and their later propagation at E."""
import sys
import time
import numpy as np
import torch
from torch.nn.attention import sdpa_kernel,SDPBackend
from torch.nn.functional import scaled_dot_product_attention as attend

from engine import Model,Batch,metadata,archive,ROOT,rotate_half
from source_plan import PARTS,PREFIXES,IDENTITY,SITES,COMPONENTS,BIT,FULL,rows,choose,plans

def plus(x):return x[1]+x[2]-x[0]
def mag(x):return x.square().sum(-1)
def rotate(x,c,s):return x*c+rotate_half(x)*s
def worst(x):return x.abs().max()


class Reads:
    """Only the selected query heads see the donor keys and values."""
    # Each edge uses an entire (key,value) pair. Index the two groups of 7.
    EDGES=((8,11),(8,10,11),(7,8))

    def __init__(self,b,n):
        self.b=b
        self.n=n
        self.layer=b.layers[16].self_attn
        self.positions=(b.r-3,b.r-2,b.r)
        self.group=torch.arange(14,device="cuda")//7
        self.donor=None

    def before(self,m,a,kw):
        self.rot=tuple(t[:,-1,None] for t in kw["position_embeddings"])
        if self.b.i==0:self.angle=tuple(t[0] for t in self.rot)

    def projected(self,m,a,h):
        q=h[:,-1].reshape(-1,14,64)
        self.q=rotate(q,*self.rot)

    def edit(self,m,a):
        x=a[0]
        n=self.n
        cache=self.b.past.layers[16]
        bank=(cache.keys,cache.values)
        # Establish the paired sources from ordinary mb and nd once at E.
        ref=self.donor is None or not self.generating
        if self.donor is None:
            self.donor=[torch.stack([v[i*n:(i+1)*n,:,p] for i,p in zip((1,1,2),self.positions)],1)
                        for v in bank]
        # In the ordinary run the last three groups are the L,R,J edits.
        # In later policy replays every group reads both donors.
        start=4*n if ref else 0
        query=self.q[start:]
        kv=[v[start:].index_select(1,self.group).clone() for v in bank]
        for j,p in enumerate(self.positions):
            heads=list(self.EDGES[j])
            g=self.group[heads]
            for v,d in zip(kv,self.donor):
                y=v.unflatten(0,(-1,n))
                donor=d[:,j].index_select(1,g)
                if ref:
                    y[0 if j<2 else 1,: ,heads,p]=donor
                    y[2,:,heads,p]=donor
                else:
                    y[:,:,heads,p]=donor
        z=attend(query[:,:,None],*kv,scale=0.125).squeeze(-2)
        out=x.clone()
        y=out[start:,-1].view(-1,14,64)
        if ref:
            y[:n,[8,10,11]]=z[:n,[8,10,11]]
            y[n:2*n,[7,8]]=z[n:2*n,[7,8]]
            y[2*n:,[7,8,10,11]]=z[2*n:,[7,8,10,11]]
        else:
            y[:,[7,8,10,11]]=z[:,[7,8,10,11]]
        return (out,)

    def hooks(self,b,add,replay):
        self.generating=replay
        add(self.layer,self.before,pre=True,with_kwargs=True)
        add(self.layer.q_proj,self.projected)
        add(self.layer.o_proj,self.edit,pre=True)


class Experiment:
    def __init__(self,s,panel):
        self.s=s
        self.n=len(panel)
        self.target=torch.tensor([m*d//100 for n,b,m,d in panel],device="cuda")
        base=[(n,b) for n,b,m,d in panel]
        conditions=[base,[(m,b)for n,b,m,d in panel],[(n,d)for n,b,m,d in panel],
                    [(m,d)for n,b,m,d in panel],base,base,base]
        self.batch=Batch(s,sum(conditions,[]))
        self.reads=Reads(self.batch,self.n)
        self.net=s.m.model
        self.checks={}
        self.sites=[]
        self.fx={}
        self.x={}
        self.terms={}
        self.size={}
        self.e=self.batch.r+1

    def record(self,b,add):
        self.reads.hooks(b,add,False)
        if b.i:return
        def save(name,x):
            return x[:,-1].unflatten(0,(len(IDENTITY),self.n))[[0,4,5,6]].clone()
        def collect(z,kind,pre,post):
            code=f"{kind}{z}"
            self.sites.append(code)
            def before(m,a,**kw):
                self.x[code]=save(code,a[0])
            def after(m,a,h):
                self.fx[code]=save(code,h[0] if kind=="A" else h)
            add(pre,before,pre=True)
            add(post,after)
        for z in range(16,24):
            layer=b.layers[z]
            if z!=16:collect(z,"A",layer.input_layernorm,layer.self_attn)
            collect(z,"M",layer.post_attention_layernorm,layer.mlp)
        def record_output(m,a):self.final=save("out",a[0])
        add(self.net.norm,record_output,pre=True)

    def attention(self,z,x):
        # Each earlier cache entry is common across the B,L,R,J branches.
        # Group seven query heads as seven queries of the same key/value head.
        w=self.s.layers[z]
        a=w.self_attn
        past=self.batch.past.layers[z]
        y=w.input_layernorm(x)
        def project(m):
            v=m(y).view(len(x),self.n,2,-1,64)
            return v
        q,k=(rotate(project(m),*self.reads.angle) for m in (a.q_proj,a.k_proj))
        v=project(a.v_proj)
        def join(pre,u):
            start=pre[:self.n,:,:self.e].unsqueeze(0).expand(len(x),-1,-1,-1,-1)
            return torch.cat([start,u],-2)
        h=attend(q,join(past.keys,k),join(past.values,v),scale=.125)
        return a.o_proj(h.reshape(*x.shape))

    def apply(self,key,x):
        z=int(key[1:])
        w=self.s.layers[z]
        if key.startswith("A"):return self.attention(z,x)
        return w.mlp(w.post_attention_layernorm(x))

    def prepare(self):
        b=self.batch
        self.ordinary=b.run(self.record,steps=4).view(len(IDENTITY),self.n,4)
        ferrors=[]
        self.start=plus(self.x["M16"])
        self.initial=self.x["M16"][3]-self.start
        self.size["H8"]={"source":mag(self.initial)}
        for k in self.sites:
            x,t=self.x[k],self.fx[k]
            if k.startswith("A"):
                cache=b.past.layers[int(k[1:])]
                for col in [cache.keys,cache.values]:
                    prefix=col[:,:,:self.e].unflatten(0,(len(IDENTITY),self.n))
                    assert torch.equal(prefix[0].expand(3,-1,-1,-1,-1),prefix[4:])
            y=self.apply(k,torch.cat([x,plus(x)[None]]))
            ferrors.append(worst(y[:4]-t))
            base=plus(t)
            current=y[4]
            source=current-base
            response=t[3]-current
            terms=dict(base=base,source=source,response=response,at_plus=current)
            stats=dict(source=mag(source),response=mag(response),joint=mag(t[3]-base))
            if k.startswith("M"):
                w=self.s.layers[int(k[1:])]
                f=w.mlp
                inp=w.post_attention_layernorm(x[:3])
                gate=f.act_fn(f.gate_proj(inp))
                up=f.up_proj(inp)
                gL,gR=gate[1:]-gate[0]
                uL,uR=up[1:]-up[0]
                cross=f.down_proj(gL*uR+gR*uL)
                unscaled=f(plus(inp))
                residual=unscaled-base-cross
                norm=current-unscaled
                terms.update(cross=cross,gate=residual,norm=norm)
                for name in COMPONENTS:stats[name]=mag(terms[name])
                torch.testing.assert_close(cross+residual+norm,source,atol=2e-5,rtol=2e-5)
            self.terms[k]=terms
            self.size[k]=stats
        self.checks["function"]=float(torch.stack(ferrors).max())
        assert self.checks["function"]<3e-4,self.checks

    def sweep(self):
        # Branch only at the first occurrence of each switch. The shared A
        # switch is introduced at A17 and reused in all later attention sites.
        x=torch.stack([self.start,self.x["M16"][3]])
        atol=[]
        for key in self.sites:
            t=self.terms[key]
            site="A" if key.startswith("A") else key
            bit=BIT[site]
            n=len(x)
            y=torch.cat([self.apply(key,c) for c in x.split(max(1,1024//self.n))])
            if n==bit:
                x=torch.cat([x+(y-t["source"]),x+y])
            else:
                assert n>bit and site=="A"
                switch=torch.arange(n,device="cuda").bitwise_and(bit).eq(0)
                x=x+torch.where(switch[:,None,None],y-t["source"],y)
            target=self.x[key]+self.fx[key]
            atol.extend((worst(x[0]-plus(target)),worst(x[-1]-target[3])))
        assert len(x)==FULL+1
        self.checks["endpoints"]=float(torch.stack(atol).max())
        self.checks["additive"]=float(worst(x[0]-plus(self.final)))
        self.checks["joint"]=float(worst(x[-1]-self.final[3]))
        assert self.checks["endpoints"]<.006,self.checks
        winners=[]
        margins=[]
        for c in x.split(max(1,512//self.n)):
            z=self.s.m.lm_head(self.net.norm(c))
            winners.append(z.argmax(-1))
            digits=z[...,15:25].clone()
            right=self.target[None,:,None].expand(len(c),-1,1)
            gold=digits.gather(-1,right).squeeze(-1)
            digits.scatter_(-1,right,-torch.inf)
            margins.append(gold-digits.max(-1).values)
            del z
        ids=torch.cat(winners).T
        gap=torch.cat(margins).T
        assert torch.isfinite(gap).all()
        self.mask_ids=ids
        self.checks["joint_id"]=int((ids[:,-1]!=self.ordinary[-1,:,0]).sum())
        return dict(ordinary=self.ordinary.transpose(0,1).tolist(),
                    winner=ids.tolist(),gap=gap.tolist(),checks=self.checks,
                    stats={k:{a:x.tolist()for a,x in v.items()}for k,v in self.size.items()})

    def restrict(self,part):
        # The adjustment at a site is a constant for each rectangle. Stop
        # replaces the site's entire response, retaining the receiving skip.
        def apply(b,add):
            self.reads.hooks(b,add,True)
            if b.i:return
            for k in ["H8",*self.sites]:
                a=k.startswith("A")
                site="A" if a else k
                flip=BIT[site]
                t={"source":self.initial} if k=="H8" else self.terms[k]
                zero=torch.zeros_like(t["source"])
                adj=[]
                locked=[]
                for mode,param in part:
                    stop=k!="H8" and mode in ("stop","both") and param in (site,"all")
                    change=zero
                    if mode=="mask" and not param&flip:change=-t["source"]
                    if mode=="both" and stop:change=-t["source"]
                    if mode in ("use","just"):
                        if k.startswith("M"):change=t[param]-t["source"]
                        elif mode=="just":change=-t["source"]
                    if mode=="exclude" and k.startswith("M"):change=-t[param]
                    if mode=="exclude20" and k=="M20":change=-t[param]
                    adj.append(t["at_plus"]+change if stop else change)
                    locked.append(stop)
                value=torch.cat(adj)
                freeze=torch.tensor(locked,device="cuda").repeat_interleave(self.n)[:,None]
                def hook(m,a,h,value=value,freeze=freeze,attn=(a or k=="H8")):
                    write=h[0] if attn else h
                    assert write.shape[1]==1
                    out=torch.where(freeze,value,write[:,0]+value)[:,None]
                    return (out,*h[1:]) if attn else out
                z=16 if k=="H8" else int(k[1:])
                w=b.layers[z]
                add(w.self_attn if a or k=="H8" else w.mlp,hook)
        return apply

    def answers(self,design):
        b=self.batch
        tokens=[]
        compare=[]
        opt=list(design.values())
        length=max(1,400//self.n)
        # Donors, positions and reference terms have already been saved.
        # Only prefix copies of B are in the cache of these generations.
        for i in range(0,len(opt),length):
            part=opt[i:i+length]
            index=torch.arange(self.n,device="cuda").repeat(len(part))
            b.past.crop(self.e)
            b.past.batch_select_indices(index)
            x=b.suffix[:self.n,-1:].index_select(0,index)
            config=self.restrict(part)
            out=[]
            for j in range(4):
                b.i=j
                logits=b.step(x,config)
                ids=logits.argmax(-1)
                out.append(ids.view(-1,self.n))
                x=ids[:,None]
            answer=torch.stack(out,-1)
            for j,(mode,mask) in enumerate(part):
                if mode=="mask":
                    compare.append((answer[j,:,0]!=self.mask_ids[:,mask]).sum())
            tokens.append(answer)
        y=torch.cat(tokens)
        self.checks["replay_id"]=int(torch.stack(compare).sum())
        self.checks["joint_replay"]=int((y[0]!=self.ordinary[-1]).any(-1).sum())
        return y.transpose(0,1).tolist()


def calibration(outputs,panel):
    ids=np.concatenate([x["winner"]for x in outputs])
    gap=np.concatenate([x["gap"]for x in outputs])
    return choose(ids,gap,[15+m*d//100 for n,b,m,d in panel])


@torch.inference_mode()
def main(bs=16,pilot=False):
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=metadata()
    meta.update(dtype="torch.float32",attention="math",tf32=False)
    choices=None
    with sdpa_kernel(SDPBackend.MATH):
        for tag in PARTS:
            panel=rows(tag)
            if pilot:panel=panel[:bs]
            s.prefix=PREFIXES[tag]
            s.template=s.t.encode(s.prefix,add_special_tokens=False)
            s.validated.clear()
            obj=dict(meta=meta,prefix=s.prefix,rows=panel,sites=SITES,ordinary=IDENTITY,
                     parts=[],batch=bs,tag=tag)
            for i in range(0,len(panel),bs):
                ex=Experiment(s,panel[i:i+bs])
                ex.prepare()
                part=ex.sweep()
                obj["parts"].append(part)
                if tag!="dev":
                    obj["plans"]=plans(choices)
                    part["answers"]=ex.answers(obj["plans"])
                if pilot or i%(4*bs)==0:
                    print(tag,i,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,part["checks"],flush=True)
                del ex
            if tag=="dev":
                choices=calibration(obj["parts"],panel)
                print(tag,choices,flush=True)
            obj["chosen"]=choices
            if not pilot:
                archive(ROOT/"data"/f"sources_{tag}.json.gz",obj)


if __name__=="__main__":main(int(sys.argv[1]))
