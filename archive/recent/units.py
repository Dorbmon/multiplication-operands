"""Separate the hundreds-token residual from other paths to the units query."""
import sys
import time
from functools import partial

import torch

from batches import Resume
from interchange import hooks
from runtime import archive
from short_sequence import followup_model
from units_plan import (KEYS, ROWS, ARMS, NAMES, ADD, BACK, TWIN, EARLY, LATE, TO_LATE,
                        TO_SPLIT, groups, select)


class Units:
    def __init__(self,key,bs):
        assert key in KEYS
        self.s=s=followup_model(key)
        self.i,heads,count,meta=select(key)
        assert s.meta()==meta
        self.att=s.layers[self.i].self_attn
        self.count=count
        self.bs=bs
        self.H=s.e+1
        self.T=s.e+2
        self.ix={k:j for j,k in enumerate(NAMES)}
        self.rows={n:torch.tensor([self.ix[k] for k in ks],device="cuda")
                   for n,ks in dict(early=EARLY+["omit"],at=EARLY+["only"],late=LATE,
                                    to_late=TO_LATE,to_split=TO_SPLIT,
                                    plus=ADD+["sham"],back=BACK+["sham_direct"]).items()}
        self.groups=groups(heads,count)
        self.pick=torch.tensor([[j in h for j in range(count)] for h in self.groups],
                               device="cuda",dtype=torch.bool)[:,None,:,None]
        self.meta=dict(key=key,meta=meta,site=self.i,heads=heads,groups=self.groups,
                       bs=bs,arms=ARMS,rows=ROWS)

    def group(self,x):
        return x.unflatten(0,(len(NAMES),self.bs))

    def pre(self,i,m,a):
        z=self.group(a[0].clone())
        pos=self.s.r if i<=self.i else self.s.e
        chosen=self.rows["early" if i<self.i else "at" if i==self.i else "late"]
        z[chosen,:,pos]=z[1,:,pos]
        if i==self.i:
            for which,source,twin in (("plus","late","twin_late"),("back","direct","twin_direct")):
                parent=z[self.ix[source]]
                assert torch.equal(z[self.ix[twin]],parent)
                others=z[self.rows[which]]
                assert torch.equal(others,parent.expand_as(others))
        return (z.flatten(0,1),*a[1:])

    def post(self,i,m,a,h):
        z=self.group(h.clone())
        z[3:,:,:self.s.e+1]=z[0:1,:,:self.s.e+1]
        for key in ("late","split"):
            z[self.rows["to_"+key],:,self.H]=z[self.ix[key],:,self.H]
        return z.flatten(0,1)

    def value(self,m,a,y):
        z=self.group(y.clone())
        assert z.shape[2]==self.s.e+4
        # Only helper rows actually change v. The measured rows take head
        # outputs, preventing any edit from entering a shared value buffer.
        z[self.ix[TWIN[0]],:,self.s.r]=z[1,:,self.s.r]
        z[self.ix[TWIN[1]],:,self.s.r]=z[0,:,self.s.r]
        self.nv+=1
        return z.reshape_as(y)

    def restrict(self,m,a):
        z=self.group(a[0].clone()).unflatten(-1,(self.count,-1))
        for which,source,twin in (("plus","late","twin_late"),("back","direct","twin_direct")):
            v=z[self.ix[twin],:,self.T]
            x=z[self.ix[source],:,self.T]
            z[self.rows[which],:,self.T]=torch.where(self.pick,v,x)
        self.no+=1
        return (z.flatten(-2).flatten(0,1),*a[1:])

    def run(self,rows):
        s=self.s
        n=len(rows)
        padded=rows+rows[-1:]*(self.bs-n)
        original=[(n,b) for n,b,d in padded]
        goal=[n*d for n,b,d in padded]
        x=s.batch(original,goal).repeat(len(NAMES),1)
        self.group(x)[1]=s.batch([(n,d) for n,b,d in padded],goal)
        self.group(x)[2]=s.batch(original,[n*b for n,b,d in padded])
        self.nv=self.no=0
        with hooks() as add:
            for i,layer in enumerate(s.layers):
                add(layer,partial(self.pre,i),pre=True)
                add(layer,partial(self.post,i))
            add(getattr(self.att,"v_norm",None) or self.att.v_proj,self.value)
            add(self.att.o_proj,self.restrict,pre=True)
            hidden=s.m.model(x,use_cache=False).last_hidden_state[:,s.e:]
        assert self.no==self.nv==1
        # Identical final projection shapes for every row, including the short batch.
        tokens=[]
        scores=[]
        j=self.ix
        for t in range(4):
            logits=s.m.lm_head(hidden[:,t].contiguous())
            cap=getattr(s.c,"final_logit_softcapping",None)
            if cap is not None:
                logits=torch.tanh(logits/cap)*cap
            y=self.group(logits)
            for k,r in (("sham","late"),("sham_direct","direct"),
                        ("copy_split","split"),("copy_late","late")):
                assert torch.equal(y[j[k]],y[j[r]]),(k,r,t)
            if t<2:
                assert torch.equal(y[0],y[2]),t
            if t==0:
                assert torch.equal(y[2:],y[0].expand_as(y[2:]))
            if t==1:
                for k in ("late","split"):
                    held=y[self.rows["to_"+k]]
                    assert torch.equal(held,y[j[k]].expand_as(held)),k
            tokens.append(y[:len(ARMS),:n].argmax(-1).cpu())
            scores.append(y[:len(ARMS),:n][:,:,s.digits+s.nl].float().cpu())
        return dict(ids=torch.stack(tokens,2).tolist(),scores=torch.stack(scores,2).tolist())


@torch.inference_mode()
def main(key,bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    study=Units(key,bs)
    tag=key+"_units"
    stage=Resume(tag+("_pilot" if pilot else ""),study.meta,["units","units_plan","scoring"])
    rows=ROWS[:bs]+ROWS[-bs+1:] if pilot else ROWS
    parts=[]
    for i in range(0,len(rows),bs):
        parts.append(stage(i,lambda:study.run(rows[i:i+bs])))
        print(tag,i,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if not pilot:
        archive(tag,dict(study.meta,parts=parts))


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
