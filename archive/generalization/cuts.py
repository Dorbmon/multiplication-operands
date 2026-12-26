"""Try every assignment to the inner expression, outer term, E and generated prefix."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from cuts_plan import (BASE, BITS, DATA, DONORS, EXAMPLE, KEYS, LEVELS, PREFIX, ROOT,
                       cases, direct, label, names, origin, tasks, words)
from subtotal import Study
from runtime import Model
from batches import Resume
from interchange import hooks


class Cut:
    encode = Study.encode

    def __init__(self,key,bs,rows):
        s = self.s = Model(key)
        s.prefix = PREFIX
        self.prefix = s.encode(PREFIX)
        assert not s.bos and len(s.layers)==24
        self.bs = bs
        self.names = names()
        self.m = len(self.names)
        self.r = len(self.prefix)+5
        self.e = self.r+1
        self.controls = len(BASE)
        self.inputs = torch.tensor([[self.encode(q) for q in words(item)] for item in rows],device="cuda")
        assert self.inputs.shape==(len(rows),self.controls,self.e+1)
        self.bits = torch.tensor([[origin(q,k&(1<<i)) for q,k in tasks()] for i in range(4)],device="cuda")
        self.lit = torch.tensor([BASE.index(direct(q,i)) for q,i in tasks()],device="cuda")
        self.refs = torch.tensor([origin(q,i) for q in DONORS for i in (0,1)],device="cuda")
        self.same = torch.tensor([self.names.index(q+"_"+label(i)) for q in DONORS for i in (0,15)],device="cuda")
        self.meta = dict(key=key,bs=bs,rows=rows,meta=s.meta(),names=self.names,bits=BITS,tokens=self.inputs.tolist())

    def move(self,m,args):
        h = args[0].clone().unflatten(0,(self.m,self.bs))
        dest = h[self.controls:]
        # D is already on the correct prompt and follows this branch's history.
        assert torch.equal(dest[:,:,:self.e+1],h[self.bits[3],:,:self.e+1])
        dest[:,:,:self.r] = h[self.bits[0],:,:self.r]
        dest[:,:,self.r] = h[self.bits[1],:,self.r]
        dest[:,:,self.e] = h[self.bits[2],:,self.e]
        return (h.flatten(0,1),*args[1:])

    def run(self,layer,start):
        s = self.s
        q = self.inputs[start:start+self.bs]
        count = len(q)
        if count<self.bs:
            q = torch.cat([q,q[-1:].expand(self.bs-count,-1,-1)])
        refs = q.transpose(0,1)
        x = torch.cat([refs,refs[self.bits[3]]]).flatten(0,1)
        logits = []
        with hooks() as add:
            add(s.layers[layer] if layer<len(s.layers) else s.m.model.norm,self.move,pre=True)
            for j in range(3):
                out = s.m(x,logits_to_keep=1,use_cache=False).logits[:,-1]
                logits.append(out[:,s.digits+s.nl])
                x = torch.cat([x,out.argmax(-1,keepdim=True)],1)
        def shape(t):
            z = t.unflatten(0,(self.m,self.bs))[:,:count]
            assert torch.equal(z[self.same],z[self.refs])
            for i in (0,16):
                off = i+self.controls
                assert torch.equal(z[off:off+8,:,0],z[off+8:off+16,:,0])
            if layer==0:
                assert torch.equal(z[self.controls:],z[self.lit])
            if layer==24:
                assert torch.equal(z[self.controls:,:,0],z[self.bits[2],:,0])
                assert torch.equal(z[self.controls:],z[self.controls:].unflatten(0,(-1,4))[:,:1]
                                   .expand(-1,4,*z.shape[1:]).flatten(0,1))
            return z.tolist()
        return dict(ids=shape(x[:,-3:]),scores=shape(torch.stack(logits,1).float()))


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    tag = "cuts_"+key
    rows = cases() if not pilot else [EXAMPLE]+cases()[-bs:]
    exp = Cut(key,bs,rows)
    sha = hashlib.sha256()
    for name in ("cuts","cuts_plan","subtotal","subtotal_plan","panel_shift"):
        sha.update((ROOT/(name+".py")).read_bytes())
    resume = Resume(tag+("_pilot" if pilot else ""),dict(exp.meta,sha=sha.hexdigest()),[])
    data = {}
    for layer in (0,12,24) if pilot else LEVELS:
        results = []
        for off in range(0,len(rows),bs):
            results.append(resume(f"{layer}_{off}",lambda:exp.run(layer,off)))
        data[str(layer)] = {k:np.concatenate([v[k] for v in results],1).tolist() for k in ("ids","scores")}
        if layer:
            for k in ("ids","scores"):
                assert data[str(layer)][k][:len(BASE)]==data["0"][k][:len(BASE)]
        print(tag,layer,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if pilot:
        return
    p = DATA/(tag+".json.gz")
    t = p.with_suffix(".part")
    t.write_bytes(gzip.compress(json.dumps(dict(exp.meta,results=data),allow_nan=False,
                         separators=(",",":")).encode(),compresslevel=4,mtime=0))
    t.replace(p)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
