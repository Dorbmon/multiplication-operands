"""Free multiplier substitutions made from three other digit values."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from steps_plan import CODES, CONTROL, DATA, HEADS, MODELS, NAMES, ROOT, TRIPLES, roster, sources, transformed
from runtime import Model
from interchange import hooks
from batches import Resume


class Study:
    def __init__(self,key,bs):
        self.s = s = Model(key)
        self.bs = bs
        i,heads = MODELS[key]
        self.att = s.layers[i].self_attn
        group = s.c.num_attention_heads//s.c.num_key_value_heads
        j = heads[0]//group
        assert j==heads[1]//group
        self.columns = slice(self.att.head_dim*j,self.att.head_dim*(j+1))
        self.n = len(NAMES)
        self.active = slice(len(CONTROL),self.n)
        self.count = self.n+len(CODES)+len(HEADS)+2
        self.twins = slice(self.n,self.count-2)
        self.index = {k:i for i,k in enumerate(NAMES)}
        permitted = torch.zeros(self.count-self.n-2,1,1,s.c.num_attention_heads,1,dtype=torch.bool)
        permitted[:,:,:,heads,:] = True
        permitted[-4,:,:,heads[1],:] = False
        permitted[-3,:,:,heads[0],:] = False
        self.take = permitted.cuda()
        assert NAMES[-4:]==["first","second","initial","later"]
        meta,bank = sources(key)
        assert meta==s.meta()
        lookup = transformed(bank)
        self.codes = torch.tensor(np.stack([lookup[k] for k in CODES]),dtype=torch.float32).bfloat16().cuda()
        self.true = CODES.index("ordinary_true")
        self.mix = CODES.index("ordinary_sum")
        self.header = dict(key=key,bs=bs,names=NAMES,meta=meta,triples=TRIPLES,rows=roster(),
                           layer=i,heads=heads,group=j,codes=self.codes.float().cpu().tolist())

    def group(self,t):
        return t.unflatten(0,(self.count,self.bs))

    def value(self,m,a,out):
        s = self.s
        y = self.group(out.clone()).flatten(3)
        assert y.shape[-1]==s.c.num_key_value_heads*self.att.head_dim
        pos = y[:,:,s.r,self.columns]
        assert torch.equal(pos[self.active],pos[self.twins])
        pos[self.index["sham"]] = pos[0]
        pos[len(CONTROL):self.n-4] = self.new
        pos[self.n-4:self.n] = self.new[self.mix]
        # Extra copies with the true value and the timing arms' histories.
        pos[-2:] = self.new[self.true]
        return y.reshape_as(out)

    def restrict(self,m,a):
        s = self.s
        z = self.group(a[0].clone()).unflatten(-1,(-1,self.att.head_dim))
        # At each query, the clones for "sum" and "true" below must have
        # exactly the same history as the intervention using that query.
        z[self.active,:,:s.e] = z[self.twins,:,:s.e]
        z[self.active,:,s.e:] = torch.where(self.take,z[self.active,:,s.e:],z[self.twins,:,s.e:])
        for arm,clone,when in ((self.index["initial"],-2,slice(s.e+1,None)),
                               (self.index["later"],-1,slice(s.e,s.e+1))):
            z[arm,:,when] = torch.where(self.take[-1],z[clone,:,when],z[arm,:,when])
        return (z.flatten(-2).flatten(0,1),)

    def run(self,rows):
        s = self.s
        count = len(rows)
        batch = rows+rows[-1:]*(self.bs-count)
        self.new = self.codes[:,[i for n,i in batch]]
        x = s.batch([(n,5) for n,i in batch]).repeat(self.count,1)
        self.group(x)[1] = s.batch([(n,TRIPLES[i][-1]) for n,i in batch])
        scores = []
        k = self.index
        with hooks() as add:
            add(self.att.v_proj,self.value)
            add(self.att.o_proj,self.restrict,pre=True)
            for step in range(4):
                assert torch.equal(self.group(x)[self.active],self.group(x)[self.twins])
                assert torch.equal(self.group(x)[self.n-2:self.n],self.group(x)[-2:])
                y = self.group(s.m(x,use_cache=False,logits_to_keep=1).logits[:,-1])
                assert torch.equal(y[k["base"]],y[k["sham"]])
                if step==0:
                    for name,anchor in (("initial","ordinary_sum"),("later","ordinary_true")):
                        assert torch.equal(y[k[name]],y[k[anchor]])
                scores.append(y[:self.n,:count][:,:,s.digits+s.nl].float().cpu())
                w = y.argmax(-1)
                w[self.twins] = w[self.active]
                w[-2:] = w[self.n-2:self.n]
                x = torch.cat([x,w.flatten()[:,None]],1)
        return dict(ids=self.group(x)[:self.n,:count,-4:].tolist(),scores=torch.stack(scores,2).tolist())


@torch.inference_mode()
def main(key,bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    t = Study(key,bs)
    tag = "steps_"+key
    sig = hashlib.sha256()
    for name in ("steps","steps_plan","notation_plan","panel_shift"):
        sig.update((ROOT/(name+".py")).read_bytes())
    stage = Resume(tag+("_pilot" if pilot else ""),dict(t.header,sha=sig.hexdigest()),[])
    rows = roster()
    if pilot:
        rows = rows[:bs]+rows[-bs+1:]
    parts = []
    for i in range(0,len(rows),bs):
        parts.append(stage(i,lambda:t.run(rows[i:i+bs])))
        if i%(20*bs)==0 or i+bs>=len(rows):
            print(tag,i,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if pilot:
        return
    out = DATA/(tag+".json.gz")
    tmp = out.with_suffix(".partial")
    tmp.write_bytes(gzip.compress(json.dumps(dict(t.header,parts=parts),allow_nan=False,
                    separators=(",",":")).encode(),mtime=0,compresslevel=4))
    tmp.replace(out)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
