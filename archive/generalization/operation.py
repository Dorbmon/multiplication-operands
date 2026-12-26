"""An operator read and later argument substitutions in the same expression."""
import gzip
import hashlib
import json
import sys
import time
import numpy as np
import torch

from operation_plan import (DATA, HEAD, LEVEL, MASKS, PREFIX, ROOT, SOLO, arms, prompts, sample)
from runtime import Model
from batches import Resume
from interchange import hooks


class Op:
    def __init__(self,bs):
        self.s = s = Model("q25")
        s.prefix = PREFIX
        self.bs = bs
        self.names,heads = arms()
        self.number = k = dict(zip(self.names,range(len(self.names)),strict=True))
        self.start = idx = k["mask0"]
        self.scan = slice(idx,idx+len(MASKS))
        self.solo = slice(k["own"],k["both"]+1)
        self.head = k["head0"]
        assert self.names[self.scan]==MASKS and self.names[self.solo]==SOLO
        assert self.names[self.head:]==list(heads)
        self.layer = s.layers[LEVEL]
        assert self.layer.self_attn.head_dim==64 and not s.bos
        self.a = len(s.encode(PREFIX))+1
        self.o,self.r,self.e = self.a+1,self.a+4,self.a+5
        self.n = len(self.names)
        inputs = [[list(map(lambda w:s.encode(PREFIX+w),pair)) for pair in prompts(t)] for t in sample()]
        self.inputs = torch.tensor(inputs,device="cuda")
        assert self.inputs.shape==(len(sample()),2,2,self.e+1)
        # Physically truncate before the right argument of the inner operation.
        self.short = short = [s.encode(PREFIX+"("+str(i)+op) for i in range(2,10) for op in "*+"]
        self.code = self.capture(short)
        first = self.inputs[:,0,:,self.a]-s.digits[2]
        sign = (self.inputs[:,0,:,self.o]==s.encode("+")[0]).long()
        assert torch.equal(sign[:,1],torch.ones_like(sign[:,1])) and not bool(sign[:,0].any())
        slots = torch.stack([first*2+sign,first.flip(1)*2+sign,
                             first*2+sign.flip(1),first.flip(1)*2+sign.flip(1)],1)
        assert slots.shape==(len(sample()),4,2)
        self.codes = self.code[slots]
        mask = torch.zeros(len(MASKS),4,dtype=torch.bool,device="cuda")
        for j in range(len(MASKS)):
            for b in range(4):
                mask[j,b] = (j>>b)&1
        self.masks = mask[:,None,None,:,None]
        sites = {"R":[self.r],"E":[self.e],"D":[self.e+1,self.e+2]}
        cells = np.zeros((len(heads),self.e+3,len(HEAD)),bool)
        for j,(who,present) in enumerate(heads.values()):
            for site in present:
                for t in sites[site]:
                    cells[j,t,who] = True
        self.take = torch.tensor(cells[:,None,None,:,:,None],device="cuda")
        self.header = dict(meta=s.meta(),bs=bs,names=self.names,heads=heads,level=LEVEL,rows=sample(),
                           tokens=inputs,prefixes=short,slots=slots.tolist(),code=self.code.view(torch.int16).cpu().tolist())

    def capture(self,short):
        out = []
        def get(m,a):
            out.append(a[0][:,-1].clone())
        with hooks() as add:
            add(self.layer,get,pre=True)
            self.s.m.model(torch.tensor(short,device="cuda"),use_cache=False)
        assert len(out)==1 and torch.isfinite(out[0]).all()
        return out[0]

    def group(self,x):
        return x.unflatten(0,(self.n,self.bs,2))

    def insert(self,j,h):
        # At boundary j swap I between the two ordinary equations. The
        # prefix up to and including '(' is identical and needs no copying.
        x = self.group(h.clone())
        seg = x[:,:,:,self.a:self.r]
        src = seg[0].flip(1)
        seg[self.number["cut"+str(j)]] = src
        if j==LEVEL+1:
            # None of the temporary interventions should supply a modified
            # segment to a later layer, except for deliberate combinations.
            seg[self.start:] = seg[:1].clone()
            for label in ("whole_late","op_late"):
                seg[self.number[label]] = src
        return x.flatten(0,2)

    def before(self,m,a,kw):
        # Obtain a head control for the same generated history as EACH
        # branch. The extra forward has no state or cache. It bypasses the
        # hooks on the decoder block but still calls the projection hooks.
        self.saving = True
        m.forward(*a,**kw)
        self.saving = False
        x = self.group(a[0].clone())
        pos = x[:,:,:,self.a:self.r]
        assert torch.equal(pos[self.start:],pos[:1].expand_as(pos[self.start:]))
        src = pos[0].flip(1)
        pos[self.scan] = torch.where(self.masks,src,pos[self.scan])
        pos[self.number["whole_late"]] = src
        pos[self.number["op_late"],:,:,1] = src[:,:,1]
        pos[self.solo,:,:,1] = self.codes[self.batch].transpose(0,1)
        pos[self.head:,:,:,1] = src[:,:,1]
        return (x.flatten(0,2),*a[1:]),kw

    def projected(self,h,label):
        if self.saving:return
        x = self.group(h.clone())
        src = x[0,:,:,self.o].flip(1)
        for name in (label,"kv"):
            x[self.number[name],:,:,self.o] = src
        return x.flatten(0,2)

    def restrict(self,m,a):
        heads = self.group(a[0]).unflatten(-1,(len(HEAD),64))
        if self.saving:
            self.old = heads[self.head:].clone()
            return
        x = heads.clone()
        x[self.head:] = torch.where(self.take[:,:,:,:heads.shape[3]],heads[self.head:],self.old)
        del self.old
        return (x.reshape(a[0].shape),*a[1:])

    def run(self,j):
        kk = list(range(j,min(j+self.bs,len(sample()))))
        n = len(kk)
        self.batch = kk+kk[-1:]*(self.bs-n)
        start = self.inputs[self.batch].transpose(0,1)
        x = start[0:1].repeat(self.n,1,1,1)
        x[1] = start[1]
        x = x.flatten(0,2)
        k = self.number
        z = []
        with hooks() as add:
            add(self.s.layers[0],lambda m,a:(self.insert(0,a[0]),*a[1:]),pre=True)
            for i,layer in enumerate(self.s.layers):
                add(layer,lambda m,a,y,i=i:self.insert(i+1,y))
            att = self.layer.self_attn
            add(self.layer,self.before,pre=True,kw=True)
            add(att.k_proj,lambda m,a,h:self.projected(h,"key"))
            add(att.v_proj,lambda m,a,h:self.projected(h,"value"))
            add(att.o_proj,self.restrict,pre=True)
            for _ in range(3):
                logits = self.s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
                a = self.group(logits)
                for label1,label2 in [("sham","base"),("mask0","base"),("cut24","base"),
                                      ("whole_late","cut14"),("kv","mask2"),("to_RED","mask2")]:
                    assert torch.equal(a[k[label1]],a[k[label2]]),(label1,label2)
                z.append(self.group(logits[:,self.s.digits+self.s.nl])[:,:n].float())
                x = torch.cat([x,logits.argmax(-1,keepdim=True)],1)
        return dict(ids=self.group(x[:,-3:])[:,:n].tolist(),scores=torch.stack(z,3).tolist())


@torch.inference_mode()
def main(bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    test = Op(bs)
    stamp = hashlib.sha256()
    for name in ["operation","operation_plan","arrival_plan","cuts_plan","subtotal_plan","panel_shift"]:
        stamp.update((ROOT/(name+".py")).read_bytes())
    cache = Resume("operation"+("_pilot" if pilot else ""),dict(test.header,sha=stamp.hexdigest()),[])
    result = []
    for j in ([0,len(sample())-1] if pilot else range(0,len(sample()),bs)):
        result.append(cache(j,lambda:test.run(j)))
        if j%(bs*5)==0 or j+bs>=len(sample()):
            print("operation",j,len(sample()),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if pilot:
        print("pilot complete")
        return
    path = DATA/"operation.json.gz"
    tmp = path.with_suffix(".part")
    out = {k:np.concatenate([v[k] for v in result],axis=1).tolist() for k in ("ids","scores")}
    tmp.write_bytes(gzip.compress(json.dumps(dict(test.header,**out),allow_nan=False,
                          separators=(",",":")).encode(),mtime=0,compresslevel=4))
    tmp.replace(path)


if __name__=="__main__":
    main(int(sys.argv[1]),"pilot" in sys.argv)
