"""Repeat the interaction decomposition at each step of a free generation."""
import sys
import time

import torch
from torch.nn.attention import SDPBackend,sdpa_kernel

from engine import Model,metadata,archive,ROOT,hooks
from sources import Experiment
from senders import Partial
from source_plan import PARTS,PREFIXES,rows
from token_plan import design


def build_masks(jobs,sites,step):
    """Compile integer switches for turning each term off at one query."""
    spec={}
    for k in ("H8",*sites):
        label="A" if k.startswith("A") else k
        state=[]
        for layout,target,op in jobs:
            active=(layout=="W" or (step<3 and "EHT"[step]in layout)) and target in ("all",label)
            if not active:mode=0
            elif op=="omit":mode=1
            elif op=="stop":mode=2
            elif op=="both":mode=3
            elif op=="cross":mode=4 if k.startswith("M") else 0
            elif op=="just":mode=5 if k.startswith("M") else 1
            else:raise ValueError(op)
            state.append(mode)
        # H8 has no incoming deviation in this experiment. Even with prior
        # generation edits all groups see the same tokens and states below 16.
        if label=="H8":
            state=[{2:0,3:1}.get(t,t) for t in state]
        if any(state):
            spec[k]=(torch.tensor(state,device="cuda")[:,None,None],max(state)>=4)
    return spec


class Follow(Experiment):
    def schedule(self,trial,add):
        self.mix.hooks(self.batch,add,True)
        def split(y):
            return y[:,0].unflatten(0,(self.sizeof,5,self.n))
        def prepare(m,a):
            # Copy 3 computes only f at the sequence of additive residuals.
            # Its attention cache is populated at that input at every query.
            y=a[0]
            assert y.shape[1]==1
            out=y.clone()
            x=split(out)
            x[:,3]=x[:,1]+x[:,2]-x[:,0]
            return (out,)
        for z in range(16,24):
            layer=self.s.layers[z]
            if z>16:add(layer.input_layernorm,prepare,pre=True)
            add(layer.post_attention_layernorm,prepare,pre=True)

        for key,(flag,usecross) in self.spec.items():
            z=16 if key=="H8" else int(key[1:])
            is_m=key.startswith("M")
            layer=self.s.layers[z]

            def change(m,a,h,key=key,flag=flag,is_m=is_m,usecross=usecross):
                w=h if is_m else h[0]
                real=w.clone()
                y=split(real)
                base=y[:,1]+y[:,2]-y[:,0]
                ref=y[:,4] if key=="H8" else y[:,3]
                response=y[:,4]-ref
                new=torch.where(flag==1,base+response,y[:,4])
                new=torch.where(flag==2,ref,new)
                new=torch.where(flag==3,base,new)
                if usecross:
                    x=split(a[0])[:,:3]
                    g=m.act_fn(m.gate_proj(x))
                    v=m.up_proj(x)
                    gl,gr=(g[:,1:]-g[:,:1]).unbind(1)
                    vl,vr=(v[:,1:]-v[:,:1]).unbind(1)
                    cross=m.down_proj(gl*vr+gr*vl)
                    new=torch.where(flag==4,y[:,4]-cross,new)
                    new=torch.where(flag==5,base+cross+response,new)
                y[:,4]=new
                return real if is_m else (real,*h[1:])
            add(layer.mlp if is_m else layer.self_attn,change)

    def generate(self,work):
        # The five streams are original, left only, right only, additive, joint.
        b=self.batch
        self.sizeof=ncopy=len(work)
        ix=torch.arange(self.n,device="cuda").repeat(5*ncopy)
        b.past.crop(self.e)
        b.past.batch_select_indices(ix)
        self.mix=Partial(self.reads)
        self.mix.map=self.mix.map[[0,28,3,0,31]].repeat(ncopy,1,1)
        x=b.suffix[:self.n,-1:].index_select(0,ix)
        selected=[]
        digits=[]
        for j in range(4):
            b.i=j
            self.spec=build_masks(work,self.sites,j)
            with hooks()as add:
                self.schedule(b,add)
                y=self.net(x,past_key_values=b.past,use_cache=True)
            assert y.past_key_values is b.past
            last=y.last_hidden_state[:,-1].unflatten(0,(ncopy,5,self.n))[:,4]
            logits=self.s.m.lm_head(last)
            ids=logits.argmax(-1)
            selected.append(ids)
            digits.append(logits[:,:,15:25].clone())
            x=ids[:,None,:,None].expand(-1,5,-1,-1).reshape(-1,1)
            del logits
        return torch.stack(selected,2),torch.stack(digits,2)

    def measurements(self,amount):
        self.prepare()
        settings=list(design().values())
        ans,confidence=[],[]
        for i in range(0,len(settings),amount):
            a,c=self.generate(settings[i:i+amount])
            ans.append(a)
            confidence.append(c)
        ids=torch.cat(ans)
        scores=torch.cat(confidence)
        assert ids.shape==(len(settings),self.n,4)
        assert scores.shape==(*ids.shape,10)
        assert torch.isfinite(scores).all()
        self.checks["same"]=int((ids[0]!=self.ordinary[-1]).any(1).sum())
        self.checks["prefix"]=sum(int((ids[i,:,:step]!=ids[0,:,:step]).any(1).sum())
           for i,(q,k,j) in enumerate(settings)
           if q and (step:="EHTW".index(q[0]) if q[0]!="W" else 0)>0)
        return dict(ids=ids.transpose(0,1).tolist(),scores=scores.transpose(0,1).tolist(),
                    ordinary=self.ordinary.transpose(0,1).tolist(),checks=self.checks)


@torch.inference_mode()
def main(bs=16,chunk=8,pilot=False):
    torch.set_float32_matmul_precision("highest")
    assert not torch.backends.cuda.matmul.allow_tf32
    s=Model()
    s.m.float()
    meta=metadata()
    meta.update(dtype="torch.float32",attention="math",tf32=False)
    with sdpa_kernel(SDPBackend.MATH):
        for tag in PARTS[1:]:
            panel=rows(tag)
            if pilot:panel=panel[:bs]
            s.prefix=PREFIXES[tag]
            s.template=s.t.encode(s.prefix,add_special_tokens=False)
            s.validated.clear()
            result=dict(meta=meta,tag=tag,batch=bs,chunk=chunk,prefix=s.prefix,rows=panel,
                        design=design(),parts=[])
            for i in range(0,len(panel),bs):
                ex=Follow(s,panel[i:i+bs])
                part=ex.measurements(chunk)
                result["parts"].append(part)
                print(tag,i,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,part["checks"],flush=True)
                del ex
            if not pilot:archive(ROOT/"data"/f"token_sources_{tag}.json.gz",result)


if __name__=="__main__":main(int(sys.argv[1]),int(sys.argv[2]))
