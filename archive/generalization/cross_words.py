"""Change only the multiplier's outgoing values on unassisted greedy trajectories."""
import gzip
import hashlib
import json
import sys
import time
import numpy as np
import torch

from cross_words_plan import (ARMS, BLOCKS, CONTROLS, DATA, DIM, GROUPS, KEYS, ROOT,
                              bank, rows, signatures, source)
from interchange import hooks
from batches import Resume
from short_sequence import followup_model


class Greedy:
    def __init__(self,key,bs):
        self.key,self.bs = key,bs
        s = self.s = followup_model(key)
        assert s.meta()==source(key)[2]["meta"] and not s.bos
        v,scale = bank(key)
        self.values = torch.tensor(v,dtype=torch.bfloat16,device="cuda")
        assert self.values.shape==(len(ARMS),len(BLOCKS),9,GROUPS,DIM)
        self.n = len(CONTROLS)+len(ARMS)
        self.start = len(CONTROLS)
        self.edits = {}
        for j,i in enumerate(BLOCKS):
            att = s.layers[i].self_attn
            assert att.head_dim==DIM and not hasattr(att,"v_norm")
            self.edits[j] = torch.tensor([k for k,t in enumerate(ARMS) if j==0 or not t.endswith("19")],
                                          device="cuda")
        self.info = dict(key=key,meta=s.meta(),rows=rows(),bs=bs,arms=ARMS,controls=CONTROLS,
                         blocks=BLOCKS,digests=signatures(),scale=scale.tolist(),
                         bank=self.values.view(torch.int16).cpu().tolist())

    def batch(self,part):
        n = len(part)
        items = part+part[-1:]*(self.bs-n)
        s = self.s
        orig = s.batch([(l,b) for l,b,d in items])
        alt = s.batch([(l,d) for l,b,d in items])
        target = torch.tensor([d-1 for l,b,d in items],device="cuda")
        ids = orig.repeat(self.n,1)
        group = lambda z:z.unflatten(0,(self.n,self.bs))
        group(ids)[1] = alt
        assert ids.shape==(self.n*self.bs,s.e+1)
        assert CONTROLS==["base","target","sham"] and self.start==3

        def value(j,z):
            x = group(z.clone())
            assert torch.equal(x[self.start:,:,s.r],x[0:1,:,s.r].expand_as(x[self.start:,:,s.r]))
            x[2,:,s.r] = x[0,:,s.r]
            k = self.edits[j]
            x[self.start+k,:,s.r] = self.values[k[:,None],j,target].flatten(-2)
            return x.flatten(0,1)

        def restore(m,a):
            # Every branch has the ordinary history through R. The changes
            # affect the equals sign and generated queries exclusively.
            x = group(a[0].clone())
            x[2:,:,:s.e] = x[0:1,:,:s.e].clone()
            return (x.flatten(0,1),*a[1:])

        scores = []
        with hooks() as add:
            for j,i in enumerate(BLOCKS):
                att = s.layers[i].self_attn
                add(att.v_proj,lambda m,a,z,j=j:value(j,z))
                add(att.o_proj,restore,pre=True)
            for _ in range(4):
                z = s.m(ids,use_cache=False,logits_to_keep=1).logits[:,-1]
                assert torch.equal(group(z)[0],group(z)[2])
                scores.append(z[:,s.digits+s.nl].float())
                ids = torch.cat((ids,z.argmax(-1,keepdim=True)),1)
        return dict(ids=group(ids[:,-4:])[:,:n].tolist(),scores=group(torch.stack(scores,1))[:,:n].tolist())


@torch.inference_mode()
def main(key,bs,pilot=False):
    assert key in KEYS
    torch.set_float32_matmul_precision("highest")
    exp = Greedy(key,bs)
    tag = "cross_words_"+key
    sig = hashlib.sha256()
    for name in ("cross_words","cross_words_plan","bridge_plan","notation_plan","panel_shift"):
        sig.update((ROOT/(name+".py")).read_bytes())
    stage = Resume(tag+("_test" if pilot else ""),dict(exp.info,sha=sig.hexdigest()),["short_sequence"])
    result = []
    for j in range(0,len(rows()),bs):
        part = rows()[j:j+bs]
        result.append(stage(j,lambda:exp.batch(part)))
        print(tag,j,len(part),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        if pilot:
            print("pilot complete")
            return
    out = DATA/(tag+".json.gz")
    tmp = out.with_suffix(".part")
    data = {k:np.concatenate([q[k] for q in result],axis=1).tolist() for k in ("ids","scores")}
    tmp.write_bytes(gzip.compress(json.dumps(dict(exp.info,**data),allow_nan=False,separators=(",",":")).encode(),
                                 mtime=0,compresslevel=4))
    tmp.replace(out)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
