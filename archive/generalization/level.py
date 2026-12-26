"""Separate the gain and the directions of a cross-checkpoint edit."""
import gzip
import hashlib
import json
import sys
import time
import torch
from level_plan import (DATA, DIM, GROUPS, KEYS, ROOT, digest, plans, rows, source, tags, values)
from batches import Resume
from bridge import Cross
from interchange import Sweep
from runtime import Model


class Gain(Cross):
    def __init__(self,s,bank):
        Sweep.__init__(self,s,plans())
        self.tables = tags()
        self.values = torch.tensor(bank,device="cuda",dtype=torch.bfloat16)
        assert self.values.shape==(len(self.tables),9,GROUPS,DIM)
        assert self.heads[19]==16 and self.sizes[19]==DIM
        assert not hasattr(s.layers[19].self_attn,"v_norm")

    def modify_v(self,v):
        if self.current is None or self.layer!=19:
            return Sweep.modify_v(self,v)
        changed = v.clone()
        x = self.regroup(changed)
        for j,e in self.ops["v"]:
            name = self.current[j]
            assert torch.equal(x[j,:,self.r],self.saved["v"][0])
            if name in ("sham","actual","replay"):
                x[j,:,self.r] = self.saved["v"][e.src]
            else:
                k = "MLD" if name=="later" else name
                z = self.values[self.tables.index(k),self.d]
                x[j,:,self.r] = z.reshape(len(self.d),-1)
        return changed


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    s = Model(key)
    assert source(key)[2]["meta"]==s.meta()
    job = Gain(s,values(key))
    spec = {k:[vars(i) for i in v] for k,v in plans().items()}
    meta = dict(key=key,meta=s.meta(),rows=rows(),bs=bs,source={k:digest(k) for k in KEYS},plans=spec,
                values=job.values.view(torch.int16).cpu().numpy().tolist())
    header = hashlib.sha256()
    for name in ["level","level_plan","bridge","bridge_plan","notation_plan","panel_shift"]:
        header.update((ROOT/(name+".py")).read_bytes())
    name = "level_"+key
    resume = Resume(name,dict(meta,signature=header.hexdigest()),["plans","scoring"])
    results = []
    for start in range(0,len(rows()),bs):
        part = rows()[start:start+bs]
        run = lambda:job.check(part)
        result = run() if pilot else resume(start,run)
        assert result["local"]==result["x100"]
        results.append(result)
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
