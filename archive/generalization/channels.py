"""Test independent subtotal assignments at the inner expression and equals sign."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from channels_plan import BASE, DATA, LEVELS, PREFIX, ROOT, assignments, cases, masks, prompts
from subtotal import Study
from runtime import Model
from batches import Resume
from interchange import hooks


class Cross:
    encode = Study.encode

    def __init__(self, key, bs, rows):
        s = self.s = Model(key)
        s.prefix = PREFIX
        self.prefix = s.encode(PREFIX)
        assert not s.bos and len(s.layers)==24
        self.bs = bs
        self.r = len(self.prefix)+5
        self.e = self.r+1
        self.inputs = torch.tensor([[self.encode(q) for q in prompts(item)] for item in rows],
                                   device="cuda")
        assert self.inputs.shape==(len(rows),len(BASE),self.e+1)
        self.task = torch.tensor(assignments(),device="cuda")
        assert self.task[:,:].max().item()==5  # Never read the control recombinations.
        self.lit = torch.tensor(masks(),device="cuda")
        self.m = len(BASE)+len(self.task)
        self.meta = dict(key=key,bs=bs,rows=rows,meta=s.meta(),base=BASE,tokens=self.inputs.tolist(),
                         assignments=assignments())
        self.same = [len(BASE)+j for j,(r,i,e) in enumerate(assignments()) if r==i==e]

    def move(self, module, args):
        h = args[0].clone().unflatten(0,(self.m,self.bs))
        r,i,e = self.task.T
        patches = h[len(BASE):]
        assert torch.equal(patches[:,:,:self.e+1], h[r,:,:self.e+1])
        patches[:,:,:self.r] = h[i,:,:self.r]
        patches[:,:,self.e] = h[e,:,self.e]
        return (h.flatten(0,1), *args[1:])

    def run(self, layer, start):
        s = self.s
        q = self.inputs[start:start+self.bs]
        count = len(q)
        if count<self.bs:
            q = torch.cat([q,q[-1:].expand(self.bs-count,-1,-1)])
        refs = q.transpose(0,1)
        x = torch.cat([refs,refs[self.task[:,0]]]).flatten(0,1)
        logits = []
        with hooks() as add:
            add(s.layers[layer],self.move,pre=True)
            for j in range(3):
                raw = s.m(x,logits_to_keep=1,use_cache=False).logits[:,-1]
                logits.append(raw[:,s.digits+s.nl])
                x = torch.cat([x,raw.argmax(-1,keepdim=True)],1)
        def group(t):
            y = t.unflatten(0,(self.m,self.bs))[:,:count]
            assert torch.equal(y[self.same],y[[4,5]])
            if layer==0:
                assert torch.equal(y[len(BASE):],y[self.lit])
            return y.tolist()
        return dict(ids=group(x[:,-3:]), scores=group(torch.stack(logits,1).float()))


@torch.inference_mode()
def main(key, bs, pilot=False):
    torch.set_float32_matmul_precision("highest")
    rows = cases()
    if pilot:
        rows = rows[:bs]+rows[-1:]
    exp = Cross(key,bs,rows)
    tag = "channels_"+key
    sha = hashlib.sha256()
    for unit in ("channels","channels_plan","subtotal","subtotal_plan","panel_shift"):
        sha.update((ROOT/(unit+".py")).read_bytes())
    stage = Resume(tag+("_pilot" if pilot else ""),dict(exp.meta,sha=sha.hexdigest()),[])
    results = {}
    for layer in LEVELS[key]:
        data = []
        for off in range(0,len(rows),bs):
            data.append(stage(f"{layer}_{off}", lambda:exp.run(layer,off)))
            if off%(bs*16)==0:
                print(tag,layer,off,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        results[str(layer)] = {k:np.concatenate([t[k] for t in data],1).tolist() for k in ("ids","scores")}
        for k in ("ids","scores"):
            assert results[str(layer)][k][:len(BASE)]==results["0"][k][:len(BASE)]
    if not pilot:
        dest = DATA/(tag+".json.gz")
        partial = dest.with_suffix(".part")
        partial.write_bytes(gzip.compress(json.dumps(dict(exp.meta,results=results),
                                  allow_nan=False,separators=(",",":")).encode(),mtime=0))
        partial.replace(dest)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
