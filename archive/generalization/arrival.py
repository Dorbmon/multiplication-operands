"""Locate the attention outputs which first transmit either term across a depth cut."""
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from arrival_plan import (BASE, DATA, HEAD, MODES, PREFIX, QUESTIONS, ROOT, SITES, arms, choose,
                          request, rows)
from subtotal import Study
from runtime import Model
from batches import Resume
from interchange import hooks


class Reads:
    encode = Study.encode

    def __init__(self,s,bs,mode,task,panel,selected):
        self.s = s
        self.bs = bs
        self.prefix = s.encode(PREFIX)
        self.r = len(self.prefix)+5
        self.e = self.r+1
        self.task = task
        self.seg = slice(0,self.r) if task=="inner" else slice(self.r,self.e)
        choices = arms(task,selected)
        self.names = BASE+list(choices)
        self.n = len(self.names)
        self.width = self.e+3
        self.count = len(BASE)
        self.att = s.layers[SITES[task]].self_attn
        assert self.att.head_dim==64 and self.att.o_proj.in_features==len(HEAD)*64
        assert s.digits==list(range(15,25)) and s.nl==[198] and not s.bos
        assert BASE==["base","source","early","original","alt","literal","late","forced"]
        windows = {"R":[self.r],"E":[self.e],"D":[self.e+1,self.e+2]}
        mask = np.zeros((len(choices),self.width,len(HEAD)),bool)
        idx = [6,7]
        for j,(heads,group,retain) in enumerate(choices.values()):
            for pos in group:
                for i in windows[pos]:
                    mask[j,i,heads] = True
            if retain:
                idx.append(j+self.count)
        self.keep = torch.tensor(idx,device="cuda")
        self.mask = torch.tensor(mask[:,None,:,:,None],device="cuda")
        tokens = [[self.plan(*request(x,task,q,r)) for q,r in QUESTIONS] for x in panel]
        self.inputs = torch.tensor(tokens,device="cuda")
        assert self.inputs.shape==(len(panel),4,len(BASE),self.width)
        self.meta = dict(key="q25",bs=bs,mode=mode,task=task,block=SITES[task],names=self.names,
                         arms=choices,rows=panel,meta=s.meta(),tokens=tokens,selected=selected)

    def plan(self,base,source,literal,old,candidate):
        def add(t,v):
            # The token after the newline for one-digit answers is never scored.
            result = self.encode(t)+self.s.encode(str(v)+"\n")[:2]
            assert result==self.s.encode(PREFIX+t+str(v)+"\n")[:self.width]
            return result
        b = add(base,candidate)
        return [b,add(source,candidate),b,add(base,old),add(source,old),add(literal,candidate),b,b]

    def start(self,m,a):
        h = a[0].clone().unflatten(0,(self.n,-1))
        assert torch.equal(h[0,:,:self.e+1],h[3,:,:self.e+1])
        assert torch.equal(h[1,:,:self.e+1],h[4,:,:self.e+1])
        assert torch.equal(h[self.count:],h[0:1].expand_as(h[self.count:]))
        h[2,:,self.seg] = h[1,:,self.seg]
        h[7,:,self.seg] = h[1,:,self.seg]
        return (h.flatten(0,1),*a[1:])

    def send(self,m,a):
        z = a[0].clone().unflatten(0,(self.n,-1)).unflatten(-1,(len(HEAD),64))
        # Replace only the selected head outputs after the last donor token.
        # Every other input to the output projection stays as in the recipient.
        assert torch.equal(z[2],z[7])
        assert torch.equal(z[self.count:],z[0:1].expand_as(z[self.count:]))
        z[self.count:] = torch.where(self.mask,z[2:3],z[0:1])
        return (z.reshape(a[0].shape),*a[1:])

    def finish(self,m,a,h):
        z = h.clone().unflatten(0,(self.n,-1))
        assert torch.equal(z[0],z[6])
        assert torch.equal(z[2],z[7])
        if self.task=="inner":
            assert torch.equal(z[2,:,self.seg],z[1,:,self.seg])
        # The donor-segment choice is independent of the incoming heads.
        z[self.keep,:,self.seg] = z[1,:,self.seg]
        return z.flatten(0,1)

    def run(self,offset):
        s = self.s
        q = self.inputs[offset:offset+self.bs]
        valid = len(q)
        if valid<self.bs:
            q = torch.cat([q,q[-1:].expand(self.bs-valid,-1,-1,-1)])
        t = q.flatten(0,1).transpose(0,1)
        x = torch.cat([t,t[:1].expand(self.n-self.count,-1,-1)]).flatten(0,1)
        layer = s.layers[SITES[self.task]]
        with hooks() as add:
            add(layer,self.start,pre=True)
            add(self.att.o_proj,self.send,pre=True)
            add(layer,self.finish)
            hidden = s.m.model(x,use_cache=False).last_hidden_state[:,self.e:]
        ids,scores = [],[]
        for chunk in hidden.split(48):
            out = s.m.lm_head(chunk)
            ids.append(out.argmax(-1))
            scores.append(out[:,:,s.digits+s.nl].float())
        def join(values):
            z = torch.cat(values).unflatten(0,(self.n,self.bs,4))[:,:valid]
            for a,b in [("none","base"),("both","forced"),("after","late")]:
                assert torch.equal(z[self.names.index(a)],z[self.names.index(b)])
            if self.task=="inner":
                assert torch.equal(z[2],z[7])
            assert torch.equal(z[0,:,:,0],z[3,:,:,0])
            assert torch.equal(z[1,:,:,0],z[4,:,:,0])
            return z.tolist()
        return dict(ids=join(ids),scores=join(scores))


@torch.inference_mode()
def main(mode,bs,pilot=False):
    assert mode in MODES and bs>0
    torch.set_float32_matmul_precision("highest")
    panel = rows(mode)
    selected = None if mode=="screen" else choose()
    if pilot:
        panel = [panel[0],panel[-1]]
    s = Model("q25")
    s.prefix = PREFIX
    sha = hashlib.sha256()
    for name in ("arrival","arrival_plan","cuts_plan","subtotal","subtotal_plan","panel_shift"):
        sha.update((ROOT/(name+".py")).read_bytes())
    for task in SITES:
        tag = f"arrival_{mode}_{task}"
        path = DATA/(tag+".json.gz")
        exp = Reads(s,bs,mode,task,panel,selected)
        cache = Resume(tag+("_pilot" if pilot else ""),dict(exp.meta,sha=sha.hexdigest()),[])
        results = []
        for off in range(0,len(panel),bs):
            results.append(cache(off,lambda:exp.run(off)))
            if off%(10*bs)==0 or off+bs>=len(panel):
                print(tag,off,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        data = {k:np.concatenate([v[k] for v in results],1).tolist() for k in ("ids","scores")}
        if not pilot:
            tmp = path.with_suffix(".part")
            tmp.write_bytes(gzip.compress(json.dumps(dict(exp.meta,**data),allow_nan=False,
                            separators=(",",":")).encode(),compresslevel=4,mtime=0))
            tmp.replace(path)
        del exp
    if pilot:
        print("pilot passed")


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
