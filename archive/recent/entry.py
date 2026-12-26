"""Factor the block-zero residual sum and follow the value it induces."""
import sys
import time
import torch

from batches import Resume
from entry_plan import KEYS, PROMPTS, MASKS, NAMES, SHADOWS, indices
from initial import Early
from interchange import hooks
from panel import sample
from repeat import set_prefix
from runtime import archive
from short_sequence import followup_model


class Factor(Early):
    def __init__(self,s):
        super().__init__(s)
        self.labels=NAMES
        self.idx,self.at=indices()
        self.r=s.r
        self.head_dim=s.layers[self.i].self_attn.head_dim
        self.heads=len(self.rest)+len(self.pair)
        self.pick=[torch.tensor([int(c in m) for m in MASKS], device="cuda") for c in "IAM"]
        self.terms={}

    def capture(self,name,h):
        self.terms[name]=self.group(h)[:2,:,self.r].clone()

    def mix(self,h):
        y=self.group(h.clone())
        i,a,m=[self.terms[name][k] for name,k in zip("IAM",self.pick)]
        mixture=(i+a)+m
        assert torch.equal(mixture[[0,-1]],y[:2,:,self.r])
        for name in ["all","stop","restore","restoreref"]:
            y[self.at[name],:,self.r]=mixture
        self.mix_count+=1
        return y.flatten(0,1)

    def value(self,h):
        v=self.group(h.clone())
        rows=v[self.at["all"],:,self.r]
        if self.step==0:
            g=rows.reshape(len(MASKS),self.n,-1,self.head_dim).float()
            assert torch.equal(rows[0],v[0,:,self.r])
            self.groups=g.shape[-2]
            assert self.heads%self.groups==0
            ids=sorted({head//(self.heads//self.groups) for head in self.pair})
            self.geometry={}
            for label,z in (("all",g),("pair",g[:,:,ids])):
                x=(z-z[:1]).flatten(2)
                d=x[-1]
                scale=d.square().sum(-1)
                assert torch.all(scale>0)
                projection=(x*d).sum(-1)/scale
                residual=(x-projection[...,None]*d).norm(dim=-1)/scale.sqrt()
                self.geometry[label]=torch.stack((projection,residual),-1).transpose(0,1).tolist()
        for name in ("supply","pair"):
            v[self.at[name],:,self.r]=rows
        for name in ("stop","restore"):
            v[self.at[name],:,self.r]=v[0,:,self.r].unsqueeze(0)
        self.v_count+=1
        return v.flatten(0,1)

    def output(self,h):
        z=self.group(h.clone())
        for mode in ("supply","pair"):
            z[self.at[mode],:,self.r]=z[0,:,self.r].unsqueeze(0)
        for mode in ("stop","restore"):
            z[self.at[mode],:,self.r]=z[self.at["all"],:,self.r]
        y=z.unflatten(-1,(self.heads,self.head_dim))
        for mode in ("pair","restore"):
            u=self.at[mode]
            source=self.at[mode+"ref"]
            keep=y[u]
            keep[:,:,self.r+1:,self.rest]=y[source][:,:,self.r+1:,self.rest]
            y[u]=keep
        self.o_count+=1
        return (z.flatten(0,1),)

    def generate(self,rows):
        self.n=len(rows)
        s=self.s
        self.mix_count=self.v_count=self.o_count=0
        x=s.batch([(n,b)for n,b,d in rows]).repeat(len(NAMES),1)
        self.group(x)[1]=s.batch([(n,d)for n,b,d in rows])
        with hooks() as add:
            l=s.layers[0]
            mix=l.linear_attn.out_proj if hasattr(l,'linear_attn') else l.self_attn.o_proj
            add(l.input_layernorm,lambda m,a:self.capture("I",a[0]),pre=True)
            add(mix,lambda m,a,h:self.capture("A",h))
            add(l.mlp,lambda m,a,h:self.capture("M",h))
            add(l,lambda m,a,h:self.mix(h))
            att=s.layers[self.i].self_attn
            assert not hasattr(att,"v_norm")
            add(att.v_proj,lambda m,a,h:self.value(h))
            add(att.o_proj,lambda m,a:self.output(a[0]),pre=True)
            for self.step in range(4):
                y=self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1].argmax(-1))
                for mode in ("pair","restore"):
                    y[self.at[mode+"ref"]]=y[self.at[mode]]
                x=torch.cat([x,y.flatten()[:,None]],1)
        assert self.mix_count==self.v_count==self.o_count==4
        ids=self.group(x)[:,:,s.e+1:]
        assert ids.shape==(len(NAMES),self.n,4)
        for mode in ("all","supply","stop","pair","restore"):
            assert torch.equal(ids[0],ids[self.at[mode][0]])
        return dict(ids=ids[:-len(SHADOWS)].transpose(0,1).tolist(),
                    groups=self.groups, geometry=self.geometry)


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    s=followup_model(key)
    rows=sample("test")
    if pilot: rows=rows[:bs]
    for name,prefix in PROMPTS.items():
        set_prefix(s,prefix)
        x=Factor(s)
        task=key+"_entry_"+name
        obj=dict(key=key,meta=s.meta(),pairs=rows,site=x.i,heads=x.heads,selected=x.pair,
                 bs=bs,masks=MASKS,names=NAMES[:-len(SHADOWS)],parts=[])
        cache=Resume(task+("_pilot" if pilot else ""),obj,
                     ["initial","repeat","entry","entry_plan","scoring"])
        for off in range(0,len(rows),bs):
            y=cache(off,lambda:x.generate(rows[off:off+bs]))
            obj["parts"].append(y)
            if off%(bs*4)==0:
                print(task,off,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if not pilot:archive(task,obj)


if __name__=="__main__":main(sys.argv[1],int(sys.argv[2]))
