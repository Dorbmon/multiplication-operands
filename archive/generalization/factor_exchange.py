"""Factorial swaps of Q, K, the non-R context, residual skip and future access to R."""
import gzip
import hashlib
import json
import sys
import time

import torch

from factor_plan import ANCHORS,BITS,DATA,PANELS,ROOT,TOTAL,names,rows,use
from batches import Resume
sys.path.insert(0,str(ROOT.parent/"circuit"))
from engine import Batch,Model,metadata


class Assignment:
    def __init__(self,s,bs):
        self.s,self.bs=s,bs
        self.names=names()
        self.n=len(self.names)
        self.start=self.n-TOTAL
        self.m=self.n+2*TOTAL
        self.edit=slice(self.start,self.n)
        self.ref=slice(self.n,None)
        self.check=slice(3,self.start)
        self.sets={k:torch.tensor([use(j,k) for j in range(TOTAL)],device="cuda")
                   for k in BITS}
        self.origin=torch.tensor([0,1,2,0,0,1,1]+[use(j,"L") for j in range(TOTAL)],device="cuda")
        self.control=torch.tensor([0,1,0,1],device="cuda")
        self.check_ids=torch.tensor([self.start+j for j in ANCHORS.values()],device="cuda")
        self.selector={k:torch.arange(TOTAL,device="cuda")+self.n+t*TOTAL for k,t in self.sets.items()}

    def group(self,x):
        return x.unflatten(0,(self.m,self.bs))

    def before(self,m,a):
        x=self.group(a[0].clone())
        original=x[self.edit,:,-1]
        assert torch.equal(original,x[self.selector["L"],:,-1])
        original.copy_(x[self.selector["S"],:,-1])
        return (x.flatten(0,1),*a[1:])

    def project(self,x,part,t):
        y=self.group(x.clone())
        y[self.edit,:,-1]=y[self.selector["Q" if part=="Q" else "C"],:,-1]
        if not t and part!="Q":
            assert y.shape[2]==2
            # The four additional controls swap only the projections at R.
            if part=="V":
                y[3:self.n,:,0]=y[2,:,0].clone()
            else:
                y[self.check,:,0]=y[self.control,:,0]
                y[self.edit,:,0]=y[self.sets["K"],:,0]
        return y.flatten(0,1)

    def configure(self,b,add):
        layer=self.s.layers[16]
        a=layer.self_attn
        add(layer,self.before,pre=True)
        for part,f in zip("QKV",(a.q_proj,a.k_proj,a.v_proj)):
            add(f,lambda m,args,h,part=part:self.project(h,part,b.i))
        if b.i==0:
            def restore(m,args):
                z=self.group(args[0].clone())
                z[:self.n,:,0]=z[self.origin,:,0]
                return (z.flatten(0,1),)
            def inspect(m,args,out):
                states=self.group(out)[:,:,0]
                assert torch.equal(states[:self.n],states[self.origin])
            add(a.o_proj,restore,pre=True)
            add(layer,inspect)

    def batch(self,part):
        n=len(part)
        part=part+[part[-1]]*(self.bs-n)
        which=self.origin.tolist()+[0]*TOTAL+[1]*TOTAL
        facts=[(r[0],r[1+t]) for t in which for r in part]
        b=Batch(self.s,facts)
        x=b.suffix
        ys,logits=[],[]
        for t in range(5):
            b.i=t
            if t:
                h=self.group(x)
                assert torch.equal(h[self.ref],h[self.edit].repeat(2,1,1))
            z=b.step(x,self.configure)
            y=self.group(z.argmax(-1))
            d=self.group(z[:,self.s.digits+[198]].float())
            for array in (y,d):
                assert torch.equal(array[self.check],array[self.check_ids])
            ys.append(y[:self.n,:n].clone())
            logits.append(d[:self.n,:n].clone())
            y[self.ref]=y[self.edit].repeat(2,1)
            x=y.reshape(-1,1)
        return dict(ids=torch.stack(ys,2).tolist(),scores=torch.stack(logits,2).tolist())


@torch.inference_mode()
def main(panel,bs,trial=False):
    assert panel in PANELS
    s=Model()
    torch.set_float32_matmul_precision("highest")
    job=Assignment(s,bs)
    items=rows(panel)
    if trial:items=items[:bs]+items[-max(bs-1,1):]
    meta=dict(meta=metadata(),prefix=s.prefix,panel=panel,items=items,names=names(),bs=bs,bits=BITS)
    sig=hashlib.sha256()
    for p in ("factor_exchange","factor_plan","identity_plan","key_plan","across_plan"):
        sig.update((ROOT/(p+".py")).read_bytes())
    sig.update((ROOT.parent/"circuit"/"engine.py").read_bytes())
    tag="factor_"+panel
    stage=Resume(tag+("_pilot" if trial else ""),dict(meta,sha=sig.hexdigest()),[])
    results=[]
    for j in range(0,len(items),bs):
        results.append(stage(j,lambda:job.batch(items[j:j+bs])))
        if not j%(5*bs):
            print(tag,j,len(items),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if trial:
        print("pilot passed",flush=True)
        return
    name=DATA/(tag+".json.gz")
    part=name.with_suffix(".tmp")
    part.write_bytes(gzip.compress(json.dumps(dict(meta,batches=results),allow_nan=False,
                                             separators=(",",":")).encode(),compresslevel=5,mtime=0))
    part.replace(name)


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
