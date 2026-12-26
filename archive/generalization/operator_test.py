"""Operation exchanges at one token of a compound expression."""
import base64
import gzip
import hashlib
import json
import sys
import time

import numpy as np
import torch

from operator_plan import (ARMS, BASE, DATA, LEVELS, PREFIX, ROOT, bank,
                           calibration, cases, prompts)
from subtotal import Study
from runtime import Model
from interchange import hooks
from batches import Resume


def pack(t):
    assert t.dtype==torch.bfloat16 and torch.isfinite(t).all()
    a = t.contiguous().view(torch.uint16).cpu().numpy().astype("<u2")
    return dict(shape=list(a.shape),bits=base64.b64encode(a.tobytes()).decode("ascii"))


def norm(v):
    return torch.linalg.vector_norm(v,dim=-1,keepdim=True)


class Experiment:
    encode = Study.encode

    def __init__(self, key, bs, rows):
        self.bs = bs
        self.levels = LEVELS[key]
        s = self.s = Model(key)
        s.prefix = PREFIX
        self.prefix = s.encode(PREFIX)
        assert not s.bos and len(s.layers)==24
        self.e = len(self.prefix)+6
        self.inputs = torch.tensor([[self.encode(x)for x in prompts(row)]for row in rows],device="cuda")
        assert self.inputs.shape==(len(rows),len(BASE),self.e+1)
        self.m = len(BASE)+len(ARMS)*2
        self.sign = torch.tensor([1.,-1.],device="cuda")[:,None,None]
        b = torch.tensor([self.encode(x)for x in bank()],device="cuda")
        activations = {i:[] for i in self.levels}
        with hooks() as add:
            for i in self.levels:
                add(s.layers[i],lambda m,a,j=i:activations[j].append(a[0][:,-1].clone()),pre=True)
            for block in b.split(32):
                s.m.model(block,use_cache=False)
        saved = torch.stack([torch.cat(activations[i]) for i in self.levels])
        assert saved.shape[:2]==(len(self.levels),2*len(calibration()))
        assert torch.equal(saved[0],saved[0,0].expand_as(saved[0]))
        delta = saved[:,1::2].float()-saved[:,::2].float()
        q = torch.tensor([x[0] for x in calibration()],device="cuda")
        self.u = torch.stack([delta[:,q==x].mean(1) for x in sorted(set(q.tolist()))]).mean(0)
        assert (norm(self.u[1:])>0).all() and norm(self.u[0]).item()==0
        self.meta = dict(key=key,bs=bs,rows=rows,meta=s.meta(),base=BASE,arms=ARMS,tokens=self.inputs.tolist(),
                         calibration=calibration(),examples=b.tolist(),states=pack(saved),axis=self.u.tolist())
        if key=="q35s":
            self.meta["suffix"] = dict(width=2,fill=s.nl[0],verify=True)

    def change(self,module,inputs):
        h = inputs[0].clone().unflatten(0,(self.m,self.bs))
        v = h[:len(BASE),:,self.e].clone()
        if self.old is None:
            self.old = v
        else:
            assert torch.equal(self.old,v)
        edits = h[len(BASE):,:,self.e].unflatten(0,(len(ARMS),2))
        assert torch.equal(edits,v[:2].unsqueeze(0).expand_as(edits))
        x = v.float()
        w = ((x[3]-x[2])+(x[5]-x[4]))*.5
        noise = ((x[2]-x[4])+(x[3]-x[5]))*.5
        u = self.u[self.index]
        proj = u*((w*u).sum(-1,keepdim=True)/u.square().sum().clamp_min(1.e-16))
        rest = w-proj
        if self.index:
            assert (norm(noise)>0).all() and (norm(w)>0).all()
        noise = noise*(norm(w)/norm(noise).clamp_min(1.e-16))
        assert torch.allclose(norm(noise),norm(w),rtol=1.e-5,atol=1.e-6)
        values = dict(identity=x[:2],literal=x[:2].flip(0),m1=x[2],s1=x[3],m2=x[4],s2=x[5])
        for name,direction in dict(delta=w,reverse=-w,nuisance=noise,fixed=u,line=proj,
                                   rest=rest,rebuilt=proj+rest).items():
            values[name] = x[:2]+self.sign*direction
        assert list(values)==ARMS
        # An E donor is always one of the four independent prompts.
        # Only the literal reference uses the opposite receiver.
        new = torch.stack([v.expand_as(x[:2])for v in values.values()])
        assert torch.isfinite(new).all()
        if not self.index:
            assert torch.equal(new,x[:2].expand_as(new))
        if self.step==0:
            self.actual = new.to(v.dtype)
        else:
            assert torch.equal(self.actual,new.to(v.dtype))
        h[len(BASE):,:,self.e] = new.flatten(0,1).to(h.dtype)
        return (h.flatten(0,1),*inputs[1:])

    def run(self,level,start):
        s = self.s
        self.old = self.actual = None
        self.index = self.levels.index(level)
        refs = self.inputs[start:start+self.bs]
        assert len(refs)==self.bs
        refs = refs.transpose(0,1)
        x = torch.cat([refs,refs[:2].repeat(len(ARMS),1,1)]).flatten(0,1)
        logits = []
        with hooks() as add:
            add(s.layers[level],self.change,pre=True)
            for step in range(3):
                self.step = step
                if "suffix" in self.meta:
                    # Keep the same sequence geometry across prefixes. Fill only
                    # unseen positions and replace each with the actual prediction.
                    padded = torch.nn.functional.pad(x,(0,2-step),value=s.nl[0])
                    h = s.m.model(padded,use_cache=False).last_hidden_state
                    y = s.m.lm_head(h[:,self.e+step].contiguous())
                    if step==2:
                        for j in (0,1):
                            check = s.m.lm_head(h[:,self.e+j].contiguous())
                            assert torch.equal(check.argmax(-1),x[:,self.e+j+1])
                            assert torch.equal(check[:,s.digits+s.nl],logits[j])
                else:
                    y = s.m(x,logits_to_keep=1,use_cache=False).logits[:,-1]
                logits.append(y[:,s.digits+s.nl])
                x = torch.cat([x,y.argmax(-1,keepdim=True)],1)
        def group(t):
            z = t.unflatten(0,(self.m,self.bs))
            assert torch.equal(z[6:8],z[:2])
            if not level:
                assert torch.equal(z[6:].unflatten(0,(len(ARMS),2)),z[:2].expand(len(ARMS),*z[:2].shape))
            return z.tolist()
        return dict(ids=group(x[:,-3:]),scores=group(torch.stack(logits,1).float()),
                    inputs=pack(self.old),responses=pack(self.actual))


@torch.inference_mode()
def main(key,bs,pilot=False):
    torch.set_float32_matmul_precision("highest")
    rows = cases()
    assert len(rows)%bs==0
    if pilot:
        rows = rows[:bs]
    exp = Experiment(key,bs,rows)
    tag = "operator_"+key
    sha = hashlib.sha256()
    for name in ("operator_test","operator_plan","subtotal","subtotal_plan","panel_shift"):
        sha.update((ROOT/(name+".py")).read_bytes())
    stage = Resume(tag+("_pilot"if pilot else ""),dict(exp.meta,sha=sha.hexdigest()),[])
    results = {}
    for level in exp.levels:
        parts = []
        for i in range(0,len(rows),bs):
            parts.append(stage(f"{level}_{i}",lambda:exp.run(level,i)))
            if i%(8*bs)==0:
                print(tag,level,i,time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
        results[str(level)] = parts
        for t,v in enumerate(parts):
            for label in ["ids","scores"]:
                assert v[label][:len(BASE)]==results["0"][t][label][:len(BASE)]
    if not pilot:
        out = DATA/(tag+".json.gz")
        tmp = out.with_suffix(".partial")
        tmp.write_bytes(gzip.compress(json.dumps(dict(exp.meta,results=results),allow_nan=False,
                                separators=(",",":")).encode(),compresslevel=4,mtime=0))
        tmp.replace(out)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"pilot" in sys.argv)
