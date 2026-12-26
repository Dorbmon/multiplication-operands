"""Can a change based only on 2*2 and 2+2 repair incompatible sources?"""
import base64
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from compatibility_plan import (ARMS, BASE, DATA, FIRST, KEY, LEVELS, PREFIX, PROBES,
                                ROOT, ROWS, calibration, prompts)
from operator_test import norm, pack
from subtotal import Study
from runtime import Model
from interchange import hooks
from batches import Resume


def unit(x):
    return x/norm(x).clamp_min(1.e-16)


def fingerprint(x):
    return hashlib.sha256(base64.b64decode(pack(x)["bits"])).hexdigest()


class Experiment:
    encode = Study.encode

    def __init__(self, bs, rows):
        self.bs = bs
        s = self.s = Model(KEY)
        s.prefix = PREFIX
        self.prefix = s.encode(PREFIX)
        assert not s.bos and len(s.layers)==24
        self.r = len(self.prefix)+5
        self.e = self.r+1
        self.m = len(BASE)+2+8*len(ARMS)
        self.inputs = torch.tensor([[self.encode(x)for x in prompts(t)] for t in rows],device="cuda")
        assert self.inputs.shape==(len(rows),len(BASE),self.e+1)
        probes = torch.tensor([self.encode(x) for x in PROBES],device="cuda")
        assert torch.equal(torch.nonzero(probes[-2]!=probes[-1]).flatten(),
                           probes.new_tensor([len(self.prefix)+2]))
        outputs = {i:[]for i in LEVELS}
        with hooks() as add:
            for i in LEVELS:
                add(s.layers[i],lambda m,a,k=i:outputs[k].append(a[0][:,-1].clone()),pre=True)
            for chunk in probes.split(32):
                s.m.model(chunk,use_cache=False)
        z = torch.stack([torch.cat(outputs[k])for k in LEVELS])
        assert torch.equal(z[0],z[0,0].expand_as(z[0]))
        self.meta = dict(key=KEY,bs=bs,rows=rows,meta=s.meta(),base=BASE,arms=ARMS,
                         tokens=self.inputs.tolist(),calibration=calibration(),
                         probes=probes.tolist(),states=pack(z),fill=s.nl[0])
        groups = [t[0]for t in calibration()]
        # In the bank, each ordered source pair has the same subtotal.
        grouped = {n:z[:,:-2].float().unflatten(1,(59,2))[:,[j for j,t in enumerate(groups)
                     if t==n]].mean(1) for n in sorted(set(groups))}
        self.directions = {}
        for p,q,c,h in rows:
            if (p,q) in self.directions:
                continue
            g = torch.stack([x for n,x in grouped.items()if n not in (p,q)])
            assert len(g)==6
            u = (g[:,:,1]-g[:,:,0]).mean(0)
            v = z[:,-1].float()-z[:,-2].float()
            noise = (g[-1]-g[0]).mean(1)
            noise -= (unit(u)*noise).sum(-1,keepdim=True)*unit(u)
            # All raw embeddings at E were checked identical above. Means
            # over unequal groups can round the same embedding differently.
            assert noise[0].abs().max().item()<1.e-6
            noise[0].zero_()
            for val in (u,v,noise):
                assert norm(val[0]).item()==0 and (norm(val[1:])>0).all()
            self.directions[p,q] = torch.stack([u,unit(v)*norm(u),unit(noise)*norm(u)],1)
        self.axes = torch.stack([self.directions[p,q]for p,q,c,h in rows],2)
        self.sign = torch.tensor([-1.,-1.,1.,1.],device="cuda")[:,None,None]

    def move(self,module,args):
        h = args[0].clone().unflatten(0,(self.m,self.bs))
        # Branch order is edit, receiver, I source (Mp, Mq, Sp, Sq).
        # The last four unaltered targets never supply an edited state.
        edits = h[len(BASE)+2:].unflatten(0,(len(ARMS),2,4))
        assert torch.equal(edits[:,:,:,:,:self.e+1],h[None,4:6,None,:,:self.e+1].expand_as(
                           edits[:,:,:,:,:self.e+1]))
        edits[:,:,:,:,:self.r] = h[None,None,:4,:,:self.r]
        sources = h[:4,:,self.e].float()
        mix = sources.roll(2,0)
        delta = sources-mix
        u,v,noise = self.axes[self.index,:,self.start:self.start+self.bs]
        line = (delta*unit(u)).sum(-1,keepdim=True)*unit(u)
        rest = delta-line
        du,dv,dn = [self.sign*a for a in (u,v,noise)]
        values = {"match":sources,"mix":mix,"v":mix+dv,"-v":mix-dv,
                  "u":mix+du,"-u":mix-du,"noise":mix+dn,
                  "split_v":sources-dv,"stay_v":sources+dv,
                  "split_u":sources-du,"stay_u":sources+du,
                  "line":mix+line,"rest":mix+rest,"rebuild":mix+(line+rest)}
        assert list(values)==ARMS
        actual = torch.stack(list(values.values())).to(h.dtype)
        if self.step==0:
            self.actual = actual
        else:
            assert torch.equal(self.actual,actual)
        edits[:,:,:,:,self.e] = actual[:,None]
        return (h.flatten(0,1),*args[1:])

    def run(self,idx,off):
        self.index,self.start = idx,off
        s = self.s
        refs = self.inputs[off:off+self.bs].transpose(0,1)
        assert refs.shape[1]==self.bs
        targets = refs[4:6].repeat_interleave(4,0).repeat(len(ARMS),1,1)
        x = torch.cat([refs,refs[4:6],targets]).flatten(0,1)
        scores = []
        with hooks() as add:
            add(s.layers[LEVELS[idx]],self.move,pre=True)
            for step in range(3):
                self.step = step
                # Keep geometry constant. Verify past decisions after both
                # placeholder tokens have been replaced with generated tokens.
                padded = torch.nn.functional.pad(x,(0,2-step),value=s.nl[0])
                z = s.m.model(padded,use_cache=False).last_hidden_state
                y = s.m.lm_head(z[:,self.e+step].contiguous())
                if step==2:
                    for j in (0,1):
                        check = s.m.lm_head(z[:,self.e+j].contiguous())
                        assert torch.equal(check.argmax(-1),x[:,self.e+j+1])
                        assert torch.equal(check[:,s.digits+s.nl],scores[j])
                scores.append(y[:,s.digits+s.nl])
                x = torch.cat([x,y.argmax(-1,keepdim=True)],1)
        def group(t):
            y = t.unflatten(0,(self.m,self.bs))
            assert torch.equal(y[10:12],y[4:6])
            if not idx:
                assert torch.equal(y[12:],y[6:10].repeat(2*len(ARMS),*([1]*(y.ndim-1))))
            return y.tolist()
        states = {}
        for j in range(self.bs):
            t = self.actual[:,:,j]
            states[str(off+j)] = (pack(t) if FIRST[off+j]==off+j else fingerprint(t))
        return dict(ids=group(x[:,-3:]),scores=group(torch.stack(scores,1).float()),states=states)


@torch.inference_mode()
def main(bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    rows = ROWS[:bs] if pilot else ROWS
    assert len(rows)%bs==0
    trial = Experiment(bs,rows)
    tag = "compatibility_"+KEY
    sha = hashlib.sha256()
    for name in ("compatibility","compatibility_plan","operator_plan","operator_test",
                 "channels_plan","subtotal","subtotal_plan","panel_shift"):
        sha.update((ROOT/(name+".py")).read_bytes())
    stage = Resume(tag+("_pilot"if pilot else ""),dict(trial.meta,sha=sha.hexdigest()),[])
    results = {}
    for idx,level in enumerate(LEVELS):
        parts,states = [],{}
        for off in range(0,len(rows),bs):
            t = stage(f"{level}_{off}",lambda:trial.run(idx,off))
            for j,entry in t.pop("states").items():
                if isinstance(entry,str):
                    orig = states[str(FIRST[int(j)])]
                    assert hashlib.sha256(base64.b64decode(orig["bits"])).hexdigest()==entry
                else:
                    states[j] = entry
            parts.append(t)
            if off%(bs*32)==0:
                print(tag,level,off,len(rows),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        data = {k:np.concatenate([t[k]for t in parts],axis=1).tolist()for k in ("ids","scores")}
        data["states"] = states
        results[str(level)] = data
        for k in ("ids","scores"):
            assert data[k][:12]==results["0"][k][:12]
    if not pilot:
        file = DATA/(tag+".json.gz")
        tmp = file.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(json.dumps(dict(trial.meta,results=results),allow_nan=False,
                             separators=(",",":")).encode(),compresslevel=4,mtime=0))
        tmp.replace(file)


if __name__=="__main__":
    main(int(sys.argv[1]),"pilot" in sys.argv)
