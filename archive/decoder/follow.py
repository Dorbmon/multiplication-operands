"""Intervene on the exact change of the MLP activation given a live recipient."""
import hashlib
import sys
import time

import torch
from torch.nn.functional import silu

from follow_plan import action, arms, cases, masks, prefix
from nonlinear import LAYERS
from settings import ROOT, HERE, write
sys.path.insert(0,str(ROOT/"recent"))
from batches import Resume
sys.path.insert(0,str(ROOT/"circuit"))
from engine import Batch, Model, metadata


class Perturb:
    """At each step, every edited equation has its own synchronized reference."""
    def __init__(self,s,bs):
        self.s = s
        self.bs = bs
        self.names = arms()
        self.index = {k:j for j,k in enumerate(self.names)}
        self.k = len(self.names)
        self.draws = masks()
        self.columns = {}
        self.rule = {}
        for i in LAYERS:
            for t in range(4):
                actions=[action(k,i,t) for k in self.names]
                self.rule[i,t] = {kind: torch.tensor([j for j,q in enumerate(actions)if q==kind],device="cuda")
                                  for kind in sorted(set(actions))}
            self.columns[i] = {tag:torch.tensor(indices,device="cuda") for tag,indices in self.draws[i].items()}
        self.write = slice(2,2+self.k)
        self.ref = slice(2+self.k,None)

    def by_arm(self,x):
        return x.unflatten(0,(2+2*self.k,self.bs))

    def alter(self,i,t,g,u,z):
        # The unchanged reference is the ordinary prompt on the history of
        # each treatment. No future token is available to either calculation.
        gw, gr = self.by_arm(g)[2:].float().chunk(2,0)
        uw, ur = self.by_arm(u)[2:].float().chunk(2,0)
        real, base = self.by_arm(z)[2:].float().chunk(2,0)
        dg,du=gw-gr,uw-ur
        p=gr.sigmoid()
        slope=p*(1+gr*(1-p))
        sg=silu(gr)
        delta=silu(gw)-sg
        L=slope*dg*ur+sg*du
        A=(delta-slope*dg)*ur
        B=delta*du
        rem=A+B
        r=real-rem
        quadratic=slope*dg*du+.5*p*(1-p)*(2+gr*(1-2*p))*dg.square()*ur
        out = real.clone()
        for name,k in self.rule[i,t].items():
            if name=="read":continue
            if name=="identity":out[k]=real[k]-rem[k]*0
            elif name=="hold":out[k]=base[k]
            elif name=="linear":out[k]=r[k]
            elif name=="direct":out[k]=base[k]+L[k]
            elif name=="rebuilt":out[k]=base[k]+L[k]+rem[k]
            elif name=="gate":out[k]=real[k]-B[k]
            elif name=="cross":out[k]=real[k]-A[k]
            elif name=="quadratic":out[k]=r[k]+quadratic[k]
            elif name=="removed":
                col=self.columns[i]["response"]
                out[k,:,col]=r[k,:,col]
            else:
                col=self.columns[i][name]
                out[k]=r[k]
                out[k,:,col]=real[k,:,col]
        # Store norms for the native change in this layer and query only.
        # These are diagnostics, never used to determine the treatments.
        self.sizes[t,i]=torch.stack([y[0].norm(dim=-1) for y in
            (real-base,L,A,B,rem,real-base-L-rem)],1)
        b=self.by_arm(z.clone())
        b[self.write]=out.to(b.dtype)
        return b.flatten(0,1)

    def configure(self,b,add):
        def value(q,v):
            y=self.by_arm(v.clone())
            assert torch.equal(y[self.write],y[self.ref])
            y[self.write]=y[1].clone()
            return y.flatten(0,1)
        b.value_edge(add,value)

        def after(m,a):
            x=self.by_arm(a[0][:,-1])
            if b.i==0:
                self.distance=(x[2].float()-x[2+self.k].float()).norm(dim=-1)
        add(b.layers[16].self_attn.o_proj,after,pre=True)
        def register(i):
            mlp=b.layers[i].mlp
            box={}
            def receive(m,args):
                y=args[0].clone()
                y[:,-1]=self.alter(i,b.i,box["g"],box["u"],y[:,-1])
                return (y,)
            add(mlp.gate_proj,lambda m,a,h:box.update(g=h[:,-1]))
            add(mlp.up_proj,lambda m,a,h:box.update(u=h[:,-1]))
            add(mlp.down_proj,receive,pre=True)
        for i in LAYERS:register(i)

    def batch(self,part):
        n=len(part)
        part=part+[part[-1]]*(self.bs-n)
        base=[(a,b) for a,b,d in part]
        target=[(a,d) for a,b,d in part]
        b=Batch(self.s,base+target+base*(2*self.k))
        x=b.suffix
        self.sizes={}
        ids,scores=[],[]
        for t in range(4):
            b.i=t
            if t:
                y=self.by_arm(x)
                assert torch.equal(y[self.write],y[self.ref])
            s=b.step(x,self.configure)
            digits=self.by_arm(s[:,self.s.digits+[198]]).float()
            prediction=self.by_arm(s.argmax(-1))
            for a in (digits,prediction):
                assert torch.equal(a[2],a[3])
                if t==0: assert torch.equal(a[2],a[2+self.index["later"]])
            ids.append(prediction[:2+self.k,:n].clone())
            scores.append(digits[:2+self.k,:n].clone())
            prediction[self.ref]=prediction[self.write]
            x=prediction.reshape(-1,1)
        stats=torch.stack([self.sizes[t,i] for t in range(4) for i in LAYERS])
        return dict(ids=torch.stack(ids,2).tolist(),scores=torch.stack(scores,2).tolist(),
                    distance=self.distance[:n].tolist(),sizes=stats.view(4,8,self.bs,6)[:,:,:n].tolist())


@torch.inference_mode()
def main(tag,bs,trial=False):
    torch.set_float32_matmul_precision("highest")
    s=Model(prefix(tag))
    job=Perturb(s,bs)
    panel=cases()
    assert len(panel)==2510
    if trial:panel=panel[:bs]+panel[-(bs-1):]
    out=dict(meta=metadata(),tag=tag,bs=bs,prefix=s.prefix,masks=job.draws,
             conditions=["clean","target",*arms()],cases=panel)
    sig=hashlib.sha256()
    for name in ("follow","follow_plan","nonlinear","settings"):
        sig.update((HERE/(name+".py")).read_bytes())
    sig.update((ROOT/"circuit"/"engine.py").read_bytes())
    key="follow_"+tag
    stage=Resume(key+("_pilot" if trial else ""),dict(out,signature=sig.hexdigest()),[])
    results=[]
    for j in range(0,len(panel),bs):
        results.append(stage(j,lambda:job.batch(panel[j:j+bs])))
        if not j%(10*bs):
            print(key,j,len(panel),time.ctime(),torch.cuda.max_memory_allocated()/2**30,flush=True)
    if trial:
        print("pilot passed",flush=True)
        return
    write(key,dict(out,data=results))


if __name__=="__main__":
    main(sys.argv[1],int(sys.argv[2]),"--pilot" in sys.argv)
