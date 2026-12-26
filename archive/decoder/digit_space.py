"""Project just the change in an actual M20 write after the two-head edit."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch

from common import Compare,magnitude
from common_plan import Option
from cutset import Bank,Full,PROMPTS,prefix
from factorizations import Recover
from replay_full import grid
from settings import development,test,DATA
from upper_cpu import REV,DIGEST,default_weights
from digit_space_plan import train,BASES,SCALES,MODES,METHODS

CLEAN=Option("base")
EDIT=Option("78")

class Projection(Compare):
    def collect(self,rule):
        token=torch.full((self.n,),28,device=self.device,dtype=torch.long)
        a,_,trace=self.step(self.embed[token],self.e,rule,True)
        skip=trace["A20"][1]
        write=trace["M20"][0]
        assert torch.equal(write+skip,trace["M20"][1])
        return skip,write,a

    def finish(self,value,rule):
        # All E entries through block 20 still come from the trajectory
        # selected by collect(). All later entries are filled before use.
        seq,gaps=[],[]
        x=Recover.step(self,value,self.e,self.mem[:,:,:self.n],start=21)
        for pos in range(self.e,self.e+4):
            if pos>self.e:x=self.step(self.embed[token],pos,rule)[0]
            peaks,chosen=(x@self.embed.T).topk(2,dim=1)
            token=chosen[:,0]
            seq.append(token)
            gaps.append(peaks[:,0]-peaks[:,1])
        return torch.stack(seq,1),torch.stack(gaps,1)

    def pack(self,items):
        y,g=[torch.stack(z,1).cpu().numpy() for z in zip(*items,strict=True)]
        return y.astype("i4"),g

    def swap(self,spaces):
        s,f,a=self.collect(CLEAN)
        t,g,b=self.collect(EDIT)
        change=g-f
        length=magnitude(change)
        assert torch.min(length)>0
        profile=[length]
        values=[f,g]
        for q in spaces.values():
            part=change@q@q.T
            other=change-part
            profile.extend([magnitude(part),magnitude(other)])
            values.extend([f+part,f+other,f+part*(length/magnitude(part)),f+other*(length/magnitude(other))])
        assert len(values)==len(METHODS)
        sizes=torch.cat(profile,1)
        assert torch.isfinite(sizes).all() and torch.min(sizes)>0
        obs=[]
        for rule,skip,m,ref in ((CLEAN,s,f,a),(EDIT,t,g,b)):
            self.collect(rule)
            again=Recover.step(self,skip+m,self.e,self.mem[:,:,:self.n],start=21)
            assert torch.equal(again,ref)
            obs.append(self.pack([self.finish(skip+y,rule) for y in values]))
        y,g=[np.stack(arr,1) for arr in zip(*obs,strict=True)]
        return dict(ids=y,gap=g,norm=sizes.cpu().numpy(),change=change.cpu().numpy())

    def specify(self,w):
        s,f,a=self.collect(CLEAN)
        first=(a@self.embed.T).argmax(-1)
        assert torch.all((16<=first)&(first<=24))
        values=[self.finish(s+f,CLEAN)]
        for scale in SCALES:
            for k in range(9):
                u=scale*(w[k]-w[first-16])
                values.append(self.finish(s+(f+u),CLEAN))
        y,g=self.pack(values)
        return dict(ids=y,gap=g)

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",choices=list(PROMPTS))
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--batch",type=int,default=320)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    m=Full(a.weights)
    m.set_prefix(PROMPTS["original"])
    sim=Projection(m,a.device,Bank(m))
    demo=development()
    src=prefix(m,[f"{n}*{b}" for n,b in demo])
    sim.prepare(src,np.zeros((len(demo),64),dtype="f4"))
    x=sim.collect(CLEAN)[1].cpu().numpy()
    del sim,src
    spaces,w=train(x)
    cases=test()
    ix={tuple(q):i for i,q in enumerate(cases)}
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        src=prefix(m,[f"{n}*{b}" for n,b in cases])
        v=src[16,1,:,1,3]
        sim=Projection(m,a.device,Bank(m))
        bases={k:sim.tensor(z.astype("f4")) for k,z in spaces.items()}
        classes=sim.tensor(w.astype("f4"))
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=cases,
                  train=demo,train_prefix=PROMPTS["original"],modes=MODES,methods=METHODS,
                  bases=BASES,scales=SCALES,batch=a.batch,rows=grid())
        output=dict(meta=json.dumps(meta),train=x)
        for label,rows in (("class",cases),("swap",grid())):
            chunks=[]
            for start in range(0,len(rows),a.batch):
                use=rows[start:start+a.batch]
                ids=np.array([ix[n,b] for n,b,*_ in use])
                diff=np.zeros_like(v[ids]) if label=="class" else v[[ix[n,d] for n,b,d in use]]-v[ids]
                sim.prepare(src[:,:,ids],diff)
                chunks.append(sim.specify(classes) if label=="class" else sim.swap(bases))
                print("digit_space",tag,label,start+len(use),len(rows),time.ctime(),
                      torch.cuda.max_memory_reserved()/2**30,flush=True)
            for k in chunks[0]:
                output[label+"_"+k]=np.concatenate([item[k] for item in chunks])
        path=DATA/f"digit_space_{tag}.npz"
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,**output)
        temp.replace(path)
        del sim,src

if __name__=="__main__":main()
