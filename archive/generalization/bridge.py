"""Use a second checkpoint's values directly or via fixed control transformations."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch
from bridge_plan import (BLOCKS, DATA, DIM, GROUPS, KEYS, PAIR, ROOT, SETS, assemble,
                         digest, plans, rows, source)
from batches import Resume
from interchange import Sweep
from runtime import Model


class Cross(Sweep):
    def __init__(self,s,tables):
        super().__init__(s,plans())
        self.values = torch.tensor(tables,device="cuda",dtype=torch.bfloat16)
        assert self.values.shape==(len(SETS),2,9,GROUPS,DIM)
        for i in BLOCKS:
            assert self.heads[i]==16 and self.sizes[i]==DIM
            assert not hasattr(s.layers[i].self_attn,"v_norm")
        assert np.isfinite(tables).all()

    def modify_v(self,v):
        if self.current is None or self.layer not in BLOCKS:
            return super().modify_v(v)
        changed = v.clone()
        x = self.regroup(changed)
        for j,e in self.ops["v"]:
            key = self.current[j]
            assert torch.equal(x[j,:,self.r],self.saved["v"][0])
            if key in ("sham","actual","actual_both"):
                x[j,:,self.r] = self.saved["v"][e.src]
            elif key=="replay":
                x[j,:,self.r] = self.saved["v"][1].clone()
            else:
                name = "raw" if key=="later" else key.split("_")[0]
                z = self.values[SETS.index(name),BLOCKS.index(self.layer),self.d]
                x[j,:,self.r] = z.reshape(len(self.d),-1)
        return changed

    def check(self,part):
        self.d = torch.tensor([d-1 for n,b,d in part],device="cuda")
        out = self.run(part)
        assert out["identity"]==out["reference"]==out["sham"]
        assert out["actual"]==out["replay"]
        first = lambda k:[v[0] for v in out[k][0]]
        assert first("clean")==first("reference")==first("later")
        assert out["clean"][1]==out["reference"][1]==out["later"][1]
        return {name:dict(ids=a,logits=b) for name,(a,b) in out.items()}


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    bank,_ = assemble(key)
    s = Model(key)
    assert source(key)[2]["meta"]==s.meta()
    job = Cross(s,bank)
    spec = {k:[vars(i) for i in v] for k,v in plans().items()}
    meta = dict(key=key,meta=s.meta(),rows=rows(),bs=bs,source={k:digest(k) for k in KEYS},plans=spec,
                values=job.values.view(torch.int16).cpu().numpy().tolist())
    header = hashlib.sha256()
    for name in ["bridge","bridge_plan","notation_plan","panel_shift"]:
        header.update((ROOT/(name+".py")).read_bytes())
    header.update(job.values.view(torch.int16).cpu().numpy().tobytes())
    name = "bridge_"+key
    resume = Resume(name,dict(meta,signature=header.hexdigest()),["plans","scoring"])
    results = []
    for start in range(0,len(rows()),bs):
        part = rows()[start:start+bs]
        run = lambda:job.check(part)
        results.append(run() if pilot else resume(start,run))
        print(key,start,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:
            print("pilot complete",flush=True)
            return
    output = DATA/(name+".json.gz")
    temp = output.with_suffix(".part")
    temp.write_bytes(gzip.compress(json.dumps(dict(meta,results=results),allow_nan=False,
                       separators=(",",":")).encode(),compresslevel=5,mtime=0))
    temp.replace(output)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
