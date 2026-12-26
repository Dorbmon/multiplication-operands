"""Greedy equations with the donor and subtracted fact chosen independently."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from baseline_plan import DATA, FACTS, LEVELS, READ, ROOT, design, variants
from batches import Resume
from interchange import hooks
from short_sequence import followup_model


class Trial:
    def __init__(self,key,bs):
        self.bs,self.key = bs,key
        self.s = s = followup_model(key)
        assert len(s.layers)==LEVELS[key] and not s.bos
        self.choices = choices = variants(key)
        self.names = ["base","zero",*choices]
        self.count = len(self.names)
        self.edges = {}
        for index,(site,t) in enumerate([(READ[key]+1,"zero"),*choices.values()],start=1):
            self.edges.setdefault(site,[]).append((index,t))
        self.h,self.lookup = {},{f:j for j,f in enumerate(FACTS)}
        x = s.batch(FACTS)
        assert x.shape==(len(FACTS),s.e)
        def collect(site,z):
            self.h[site] = z[:,-2:].clone()
        with hooks() as add:
            self.attach(add,collect)
            z = s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
        assert set(self.h)==set(self.edges)
        for _ in range(4):
            x = torch.cat([x,z.argmax(-1,keepdim=True)],1)
            if _<3:
                z = s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
        stamp = hashlib.sha256()
        for j in sorted(self.h):
            t = self.h[j]
            assert torch.isfinite(t).all() and t.shape[:2]==(len(FACTS),2)
            stamp.update(t.contiguous().view(torch.uint8).cpu().numpy().tobytes())
        self.bank = dict(meta=s.meta(),bs=bs,key=key,variants=choices,names=self.names,
                         source_sha=stamp.hexdigest(),facts=FACTS,clean=x[:,-4:].tolist(),panel=design())

    def attach(self,add,callback):
        for j in self.edges:
            if j==len(self.s.layers):
                add(self.s.layers[-1],lambda m,a,h,j=j:callback(j,h))
            else:
                def pre(m,a,j=j):
                    y = callback(j,a[0])
                    return None if y is None else (y,*a[1:])
                add(self.s.layers[j],pre,pre=True)

    def batch(self,trials):
        n = len(trials)
        part = trials+trials[-1:]*(self.bs-n)
        s = self.s
        x = s.batch([v[:2] for v in part]).repeat(self.count,1)
        pos = x.shape[1]-2
        assert pos in (s.r-1,s.r)
        donor,subtract = (torch.tensor([self.lookup[v[i:i+2]] for v in part],device="cuda")
                          for i in (2,4))
        changes = {j:h[donor].float()-h[subtract].float() for j,h in self.h.items()}
        def group(y):
            return y.unflatten(0,(self.count,self.bs))
        def modify(j,z):
            a = group(z.clone())
            # All branches still awaiting their intervention have the
            # ordinary prompt at R and E, irrespective of generated tokens.
            cells = a[:,:,pos:pos+2]
            for i,where in self.edges[j]:
                if step==0:
                    assert torch.equal(cells[i],cells[0])
                if where=="RE":
                    cells[i] = cells[i].float()+changes[j]
                elif where=="zero":
                    cells[i] = cells[i].float()+(changes[j]-changes[j])
                else:
                    t = "RE".index(where)
                    cells[i,:,t] = cells[i,:,t].float()+changes[j][:,t]
            return a.flatten(0,1)
        scores = []
        with hooks() as add:
            self.attach(add,modify)
            for step in range(4):
                z = s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1]
                assert torch.equal(group(z)[0],group(z)[1])
                scores.append(group(z[:,s.digits+s.nl])[:,:n])
                x = torch.cat((x,z.argmax(-1,keepdim=True)),1)
        return dict(ids=group(x[:,-4:])[:,:n].tolist(),
                    logits=torch.stack(scores,2).float().tolist())


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in READ and bs>0
    torch.set_float32_matmul_precision("highest")
    test = Trial(key,bs)
    exp = "baseline_"+key
    stamp = hashlib.sha256()
    for name in ["baseline","baseline_plan"]:
        stamp.update((ROOT/(name+".py")).read_bytes())
    cache = Resume(exp+("_pilot" if pilot else ""),dict(test.bank,sha=stamp.hexdigest()),["short_sequence"])
    out = dict(test.bank)
    for part in ["isolated","questions"]:
        trials = out["panel"][part]
        result = []
        for j in range(0,len(trials),bs):
            trial = trials[j:j+bs]
            result.append(cache(part+str(j),lambda:test.batch(trial)))
            if j%(bs*4)==0 or j+bs>=len(trials):
                print(exp,part,j,len(trials),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
            if pilot:break
        if not pilot:
            out[part] = {k:np.concatenate([q[k] for q in result],axis=1).tolist() for k in ("ids","logits")}
    if pilot:
        print("pilot complete")
        return
    path = DATA/(exp+".json.gz")
    tmp = path.with_suffix(".part")
    tmp.write_bytes(gzip.compress(json.dumps(out,allow_nan=False,separators=(",",":")).encode(),mtime=0,compresslevel=4))
    tmp.replace(path)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
