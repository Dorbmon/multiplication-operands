"""Supply the left and right factors in a local MLP interaction via named heads."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel
from torch.nn.functional import scaled_dot_product_attention as attend

from engine import Model,metadata,archive,ROOT
from sources import Experiment,Reads
from source_plan import PARTS,PREFIXES,rows
from sender_plan import LEFT,RIGHT,PAIRS,MAIN,FULL_PAIR,SMALL,detail,enumerate_runs,key


def scaled(v,reference):
    return v*(reference.norm(dim=-1,keepdim=True)/v.norm(dim=-1,keepdim=True).clamp_min(1e-12))


class Partial(Reads):
    """Causal keys and values for every possible set of the five suppliers."""
    def __init__(self,known):
        super().__init__(known.b,known.n)
        self.donor=known.donor
        self.indices=[i for i in range(14) if i in LEFT or i in RIGHT]
        self.map=torch.tensor([[[h in e for h in self.indices]for e in detail(pair)]
                   for pair in [(i,j)for i in range(8)for j in range(4)]],
                   dtype=torch.bool,device="cuda")

    def edit(self,m,a):
        bank=self.b.past.layers[16]
        x=a[0]
        chosen=self.indices
        g=self.group[chosen]
        mask=self.map
        assert x.shape[0]==len(mask)*self.n
        kv=[]
        for col,donor in zip([bank.keys,bank.values],self.donor):
            v=col.index_select(1,g)
            y=v.unflatten(0,(len(mask),self.n))
            for i,pos in enumerate(self.positions):
                ok=mask[:,int(i==2),:] & torch.tensor(
                        [h in self.EDGES[i]for h in chosen],device="cuda")
                y[:,:,:,pos]=torch.where(
                    ok[:,None,:,None],donor[:,i].index_select(1,g)[None],y[:,:,:,pos])
            kv.append(v)
        h=attend(self.q[:,chosen,None],*kv,scale=.125).squeeze(-2)
        y=x.clone()
        selected=mask.any(1).repeat_interleave(self.n,0)
        out=y[:,-1].view(-1,14,64)
        out[:,chosen]=torch.where(selected[:,:,None],h,out[:,chosen])
        return (y,)


class Senders(Experiment):
    def replay(self,ncopy,configure):
        b=self.batch
        ix=torch.arange(self.n,device="cuda").repeat(ncopy)
        b.past.crop(self.e)
        b.past.batch_select_indices(ix)
        x=b.suffix[:self.n,-1:].index_select(0,ix)
        ids=[]
        for i in range(4):
            b.i=i
            tok=b.step(x,configure).argmax(-1)
            ids.append(tok.view(ncopy,self.n))
            x=tok[:,None]
        return torch.stack(ids,-1)

    def suppliers(self):
        reads=Partial(self.reads)
        self.actual={}
        def record(b,add):
            reads.hooks(b,add,True)
            if b.i:return
            for z in range(16,24):
                def get(m,a,z=z):self.actual[z]=a[0][:,0].unflatten(0,(8,4,self.n)).clone()
                add(b.layers[z].post_attention_layernorm,get,pre=True)
        ids=self.replay(32,record)
        ctl=ids.view(8,4,self.n,4)
        self.checks["control_ids"]=int((torch.stack([ctl[0,0],ctl[7,0],ctl[0,3],ctl[7,3]])!=
                                      self.ordinary[[0,4,5,6]]).any(-1).sum())
        self.channels={}
        self.geom={}
        errors=[]
        for z in range(16,24):
            v=self.actual[z]
            w=self.s.layers[z]
            m=w.mlp
            norm=w.post_attention_layernorm
            def parts(x):
                t=norm(x)
                return m.act_fn(m.gate_proj(t)),m.up_proj(t)
            gate,up=parts(v)
            # The left read uses no changed right input and vice versa.
            gl,ul=gate[:,0]-gate[0,0],up[:,0]-up[0,0]
            gr,ur=gate[0]-gate[0,0],up[0]-up[0,0]
            c=m.down_proj(gl[:,None]*ur+gr*ul[:,None])
            assert c[:1].count_nonzero()==0 and c[:,:1].count_nonzero()==0
            errors.append((c[7,3]-self.terms[f"M{z}"]["cross"]).abs().max())
            self.channels[z]=c
            if z!=20:continue
            base=v[0,0]
            shifts=self.actual[16]-self.actual[16][0,0]
            g0,u0=parts(base)
            self.control={}
            for a,b in MAIN:
                x,y=parts(base+shifts[a,0])
                p,q=parts(base+shifts[0,b])
                direct=m.down_proj((x-g0)*(q-u0)+(p-g0)*(y-u0))
                lterm=m.down_proj(gl[a]*ur[b])
                rterm=m.down_proj(gr[b]*ul[a])
                errors.append((c[a,b]-lterm-rterm).abs().max())
                self.control[a,b]=dict(direct=direct,direct_size=scaled(direct,c[7,3]),
                    left_gate=lterm,right_gate=rterm,reverse=-c[a,b],
                    other=scaled(c[a,b].roll(-1,0),c[7,3]))
            for pair in PAIRS:
                for name,t in [("actual",c[pair]),*self.control.get(pair,{}).items()]:
                    cosine=torch.nn.functional.cosine_similarity(t,c[7,3],dim=-1)
                    size=t.norm(dim=-1)/c[7,3].norm(dim=-1)
                    err=(t-c[7,3]).norm(dim=-1)/c[7,3].norm(dim=-1)
                    self.geom[key(pair)+"_"+name]=torch.stack([cosine,size,err],-1).tolist()
        self.checks["cross"]=float(torch.stack(errors).max())
        assert self.checks["cross"]<.001,self.checks
        return ids

    def alter(self,work):
        def arm(b,add):
            self.reads.hooks(b,add,True)
            if b.i:return
            for k in ["H8",*self.sites]:
                z=16 if k=="H8" else int(k[1:])
                local=k.startswith("M")
                terms=self.terms[k] if k!="H8" else dict(source=self.initial)
                old=terms["source"]
                mask=[]
                shifts=[]
                for mode,a,d,control in work:
                    assert mode!="read"
                    change=torch.zeros_like(old)
                    absolute=False
                    if mode=="stack":
                        change=(self.channels[z][a,d]-old) if local else -old
                    elif mode=="start" and (z<20 or k=="A20"):
                        change=-old
                    elif k=="M20":
                        full=terms["cross"]
                        target=self.channels[20][a,d]
                        if control not in ("actual","zero"):target=self.control[a,d][control]
                        if mode=="matched":target=scaled(target,full)
                        if mode=="start":
                            change=terms["base"]+target
                            absolute=True
                        else:change=target-full
                    mask.append(absolute)
                    shifts.append(change)
                delta=torch.cat(shifts)
                write=torch.tensor(mask,device="cuda").repeat_interleave(self.n)[:,None]
                def hook(m,a,h,local=local,delta=delta,write=write):
                    y=h if local else h[0]
                    assert y.shape[1]==1
                    u=torch.where(write,delta,y[:,0]+delta)[:,None]
                    return u if local else (u,*h[1:])
                w=b.layers[z]
                add(w.mlp if local else w.self_attn,hook)
        return arm

    def run(self,design):
        self.prepare()
        order=list(design.values())
        assert order[:32]==[("read",a,d,"actual")for a in range(8) for d in range(4)]
        first=self.suppliers()
        answers=[first]
        for i in range(32,len(order),32):
            work=order[i:i+32]
            answers.append(self.replay(len(work),self.alter(work)))
        y=torch.cat(answers)
        assert y.shape==(len(order),self.n,4)
        self.checks["identity"]=int((y[31]!=y[list(design).index("replace73")]).any(-1).sum())
        return dict(observed=self.ordinary.transpose(0,1).tolist(),ids=y.transpose(0,1).tolist(),
                    geometry=self.geom,checks=self.checks)


@torch.inference_mode()
def main(bs=16,pilot=False):
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=metadata()
    meta.update(dtype="torch.float32",attention="math",tf32=False)
    design=enumerate_runs()
    with sdpa_kernel(SDPBackend.MATH):
        for tag in PARTS[1:]:
            panel=rows(tag)
            if pilot:panel=panel[:bs]
            s.prefix=PREFIXES[tag]
            s.template=s.t.encode(s.prefix,add_special_tokens=False)
            s.validated.clear()
            obj=dict(meta=meta,tag=tag,batch=bs,rows=panel,prefix=s.prefix,design=design,parts=[])
            for i in range(0,len(panel),bs):
                ex=Senders(s,panel[i:i+bs])
                part=ex.run(design)
                obj["parts"].append(part)
                if i%(4*bs)==0:print(tag,i,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,part["checks"],flush=True)
                del ex
            if not pilot:archive(ROOT/"data"/f"senders_{tag}.json.gz",obj)


if __name__=="__main__":main(int(sys.argv[1]))
