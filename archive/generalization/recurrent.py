"""Separate convolution taps from the state update at the right operand."""
import gzip
import hashlib
import json
import sys
import time
from unittest.mock import patch

import torch

from recur_plan import (ALL, BITS, DATA, DEPTH, DIRECT, PANELS, ROOT, branches,
                        label, names, rows)
from identity import Exchange
from runtime import Model
from interchange import hooks
from batches import Resume


class TwoBlocks(Exchange):
    def __init__(self,s,bs):
        self.s,self.bs = s,bs
        assert s.key=="q35s" and len(s.layers)==DEPTH and not s.bos
        self.r,self.e = s.r+1,s.e+1
        self.read = 15
        self.att = s.layers[15].self_attn
        self.unit = s.layers[12].linear_attn
        self.test = False  # Every head receives the target value. No pair-only arm.
        self.masks = branches()
        self.work = self.names = names()
        self.start,self.end = 5,len(self.names)
        self.table = [0,ALL,*self.masks.values()]
        self.bits = torch.tensor([[(m>>i)&1 for m in self.table] for i in range(DEPTH)],device="cuda")
        self.who = {b:torch.tensor([(m>>j)&1 for m in range(16)],device="cuda")
                    for j,b in enumerate(BITS[:2])}
        self.split = slice(self.start,self.start+16)
        self.direct = torch.tensor([self.names.index("direct_"+label(i)) for i in DIRECT],device="cuda")
        self.check = torch.tensor([self.names.index(label(i)) for i in DIRECT],device="cuda")

    def assign(self,z,name):
        assert z.shape[1]>self.r
        x = self.grouped(z.clone())
        x[self.split,:,self.r] = x[:2,:,self.r].index_select(0,self.who[name])
        return x.flatten(0,1)

    def batch(self,part):
        module = sys.modules[type(self.unit).__module__]
        fn = module.torch_chunk_gated_delta_rule
        active = []
        seen = []

        def conv(m,args,out):
            assert not active
            active.append(True)
            return self.assign(out,"C")

        def replace(q,k,v,*args,**kw):
            if active:
                assert not args and kw["initial_state"] is None and not kw["output_final_state"]
                active.pop()
                seen.append(q.shape[1])
                q,k,v = (self.assign(z,"H") for z in (q,k,v))
                for term in ("g","beta"):
                    kw[term] = self.assign(kw[term],"H")
            return fn(q,k,v,*args,**kw)

        def after(m,args,out):
            assert not active and len(seen)>0

        def check(m,args,out):
            z = self.grouped(out)
            assert torch.equal(z.index_select(0,self.direct),z.index_select(0,self.check))

        with hooks() as add, patch.object(module,"torch_chunk_gated_delta_rule",replace):
            add(self.unit.in_proj_qkv,conv)
            add(self.unit,after)
            add(self.s.m.lm_head,check)
            result = super().batch(part)
        assert seen==list(range(self.e+1,self.e+6))
        return result


@torch.inference_mode()
def main(panel,bs,pilot=False):
    assert panel in PANELS
    torch.set_float32_matmul_precision("highest")
    s = Model("q35s")
    exp = TwoBlocks(s,bs)
    tag = "recur_"+panel
    items = rows(panel)
    if pilot:
        items = items[:bs]+items[-max(1,bs-1):]
    meta = dict(meta=s.meta(),masks=branches(),names=names(),cases=items,bs=bs,mode=panel,bits=BITS)
    code = hashlib.sha256()
    for name in ["recurrent","recur_plan","identity","identity_plan","across_plan","panel_shift"]:
        code.update((ROOT/(name+".py")).read_bytes())
    resume = Resume(tag+("_pilot" if pilot else ""),dict(meta,code=code.hexdigest()),[])
    data = []
    for j in range(0,len(items),bs):
        data.append(resume(j,lambda:exp.batch(items[j:j+bs])))
        if j%(bs*5)==0:
            print(tag,j,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if pilot:
        print("all eight controls passed",flush=True)
        return
    path = DATA/(tag+".json.gz")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(dict(meta,data=data),separators=(",",":"),allow_nan=False).encode(),mtime=0))
    tmp.replace(path)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
