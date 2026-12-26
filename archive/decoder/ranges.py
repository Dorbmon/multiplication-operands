"""Restrict post-gate channels to their development ranges during free generation."""
import base64
import hashlib
import sys
import time

import torch

from ranges_plan import (BRANCHES, EDITS, GAIN, LEVELS, calibration, cases,
                         prefix, selected)
from settings import HERE, ROOT, write
sys.path.insert(0,str(ROOT/"recent"))
from batches import Resume
sys.path.insert(0,str(ROOT/"circuit"))
from engine import Batch, Model, metadata, plus


def packed(x):
    return base64.b64encode(x.detach().contiguous().cpu().numpy().tobytes()).decode("ascii")


def bounds(s):
    facts = calibration()
    records,outputs = [],[]
    for j in range(0,len(facts),52):
        b = Batch(s,facts[j:j+52])
        states = {}
        def configure(q,add):
            def record(i,inputs):
                states[q.i,i] = inputs[0][:,-1].clone()
            for i in LEVELS:
                add(q.layers[i].mlp.down_proj,lambda m,a,i=i:record(i,a),pre=True)
        outputs.extend(b.run(configure,steps=4).tolist())
        assert len(states)==32
        records.append(torch.stack([states[t,i] for t in range(4)for i in LEVELS]))
    x = torch.cat(records,1)
    assert x.shape==(32,len(facts),4864) and x.dtype==torch.bfloat16
    lo,hi = x.aminmax(dim=1)
    assert torch.isfinite(x).all() and torch.equal(x,x.clamp(lo[:,None],hi[:,None]))
    limits = torch.stack([lo,hi]).unflatten(1,(4,8))
    data = dict(rows=facts,ids=outputs,shape=list(limits.shape),
                bounds=packed(limits.view(torch.uint16)),
                sha256=hashlib.sha256(x.contiguous().view(torch.uint16).cpu().numpy().tobytes()).hexdigest())
    return limits,data


class Ranges:
    def __init__(self,s,bs):
        self.s,self.bs = s,bs
        limits,self.data = bounds(s)
        self.pairs = {(t,i):limits[:,t,i-16]for t in range(4)for i in LEVELS}
        self.keep = {}
        for k,cols in selected().items():
            mask = torch.zeros(4864,dtype=torch.bool,device="cuda")
            mask[cols] = True
            assert mask.sum().item()==128
            self.keep[int(k)] = mask
        self.index = {name:j for j,name in enumerate(EDITS)}
        self.rows = 1+len(EDITS)*len(BRANCHES)

    def groups(self,x):
        return x.unflatten(0,(self.rows,self.bs))[1:].unflatten(0,(4,len(EDITS)))

    def value(self,q,w,h,cache):
        # The natural target is the first group. Only this group's ordinary
        # R value is available to the H7, Gain and Pair branches.
        a = self.groups(w[:,:,q.r,None])
        v = self.groups(cache.values[:,1,q.r]).float()
        assert torch.equal(v[:,:1].expand_as(v),v)
        assert torch.equal(v[1:2].expand_as(v[1:]),v[1:])
        delta = v[0]-v[1]
        z = self.groups(h)
        assert z.untyped_storage().data_ptr()==h.untyped_storage().data_ptr()
        d7 = a[1:,:,:,7]*torch.tensor([1.,GAIN,1.],device=h.device)[:,None,None,None]*delta
        z[1:,:,:,7] = plus(z[1:,:,:,7],d7)
        z[3,:,:,8] = plus(z[3,:,:,8],a[3,:,:,8]*delta)
        self.calls += 1

    def restrict(self,t,i,args):
        y = args[0].clone()
        a = self.groups(y[:,-1])
        assert y.untyped_storage().data_ptr()==a.untyped_storage().data_ptr()
        lo,hi = self.pairs[t,i]
        ordinary = a[:,0].clone()
        assert torch.equal(ordinary,a[:,1])
        limited = a.clamp(lo,hi)
        # Count excursions on each original trajectory before any clipping.
        error = ordinary.float()-limited[:,0].float()
        self.size[t,i] = torch.stack([(error!=0).sum(-1).float(),
                                     error.square().sum(-1),ordinary.float().square().sum(-1)],-1)
        a[:,1] = a[:,1].clamp(a[:,1],a[:,1])
        for name in ("All","Before" if i<20 else "M20" if i==20 else "After",
                     "First" if t==0 else "Later"):
            j = self.index[name]
            a[:,j] = limited[:,j]
        for name,keep in [("Selected",self.keep[i]),("Rest",~self.keep[i])]:
            j = self.index[name]
            a[:,j] = torch.where(keep,limited[:,j],a[:,j])
        j = self.index["Wide"]
        width = (hi.float()-lo.float())/2
        a[:,j] = a[:,j].float().clamp(lo-width,hi+width).to(a.dtype)
        assert torch.equal(ordinary,a[:,0]) and torch.equal(ordinary,a[:,1])
        return (y,*args[1:])

    def configure(self,b,add):
        b.value_edge(add,None,collect=self.value)
        for i in LEVELS:
            add(b.layers[i].mlp.down_proj,lambda m,a,i=i:self.restrict(b.i,i,a),pre=True)

    def run(self,part):
        size = len(part)
        part = part+part[-1:]*(self.bs-size)
        base = [(n,b)for n,b,d in part]
        goals = [(n,d)for n,b,d in part]
        b = Batch(self.s,base+goals*len(EDITS)+base*(3*len(EDITS)))
        self.calls,self.size = 0,{}
        x = b.suffix
        ids,scores = [],[]
        for j in range(4):
            b.i = j
            y = b.step(x,self.configure)
            x = y.argmax(-1,keepdim=True)
            for data,value in [(ids,x[:,0]),(scores,y[:,self.s.digits+[198]].float())]:
                a = self.groups(value)
                assert torch.equal(a[:,0],a[:,1])
                if not j:
                    assert torch.equal(a[:,0],a[:,self.index["Later"]])
                    assert torch.equal(a[:,self.index["All"]],a[:,self.index["First"]])
                data.append(value.unflatten(0,(self.rows,self.bs))[:,:size].clone())
        assert self.calls==4 and len(self.size)==32
        stats = torch.stack([self.size[t,i]for t in range(4)for i in LEVELS])[:,:,:size]
        assert torch.isfinite(stats).all()
        return dict(ids=torch.stack(ids,2).tolist(),scores=torch.stack(scores,2).tolist(),
                    size=size,stats=packed(stats))


@torch.inference_mode()
def main(tag,bs,pilot=False):
    assert sys.byteorder=="little"
    torch.set_float32_matmul_precision("highest")
    s = Model(prefix(tag))
    trial = Ranges(s,bs)
    panel = cases()
    assert len(panel)==2510
    if pilot:
        panel = panel[:bs]+panel[-(bs-1):]
    header = dict(tag=tag,bs=bs,prefix=s.prefix,meta=metadata(),cases=panel,selected=selected(),
                  calibration=trial.data,branches=BRANCHES,edits=EDITS,gain=GAIN)
    sha = hashlib.sha256()
    for name in ("ranges","ranges_plan","follow_plan","nonlinear","settings"):
        sha.update((HERE/(name+".py")).read_bytes())
    sha.update((ROOT/"circuit"/"engine.py").read_bytes())
    key = "ranges_"+tag
    stage = Resume(key+("_pilot"if pilot else ""),dict(header,signature=sha.hexdigest()),[])
    parts = []
    for j in range(0,len(panel),bs):
        parts.append(stage(j,lambda:trial.run(panel[j:j+bs])))
        if j%(10*bs)==0:
            print(key,j,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if not pilot:
        write(key,dict(header,data=parts))


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
