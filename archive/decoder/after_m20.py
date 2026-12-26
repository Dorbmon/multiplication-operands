"""Disentangle a visible first digit from the keys and values present at E."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cutset import Bank,Full,PROMPTS,prefix
from after_m20_plan import plans,SOURCES,SITES
from digit_space import Projection,CLEAN,EDIT,Recover,train,test,development,grid,REV,DIGEST,default_weights,DATA

class Continuation(Projection):
    def replay22(self,q,k,v,h,pos):
        # The default result h uses the selected state for the other
        # eleven heads. Recompute attention at identical queries for
        # just the specified heads before the ordinary output map.
        other,heads,kind,when=self.condition
        active=(when=="all" or (pos==self.e+1)==(when=="first"))
        want=self.sender if active else self.saved
        if when=="all" and kind=="both" and self.use==other:return h
        kk,vv=k.clone(),v.clone()
        if kind!="value":kk[:,:,self.e]=want[1,0]
        if kind!="key":vv[:,:,self.e]=want[1,1]
        scores=(q.view(self.n,2,7,64)@kk.transpose(-1,-2))*.125
        new=(torch.softmax(scores,-1)@vv).reshape(self.n,14,64)
        old=h.reshape(self.n,14,64).clone()
        old[:,list(heads)]=new[:,list(heads)]
        return old.reshape(self.n,896)

    def later(self,first,source,rule):
        shared,mask,heads,kind,when=rule
        self.use=bool(mask&2)
        other=bool(mask&4)
        self.sender=source if self.use else self.saved
        self.condition=(other,heads,kind,when)
        for i,bit in enumerate((1,4,8)):
            value=source if mask&bit else self.saved
            self.mem[21+i,:,:self.n,:,self.e]=value[i]
        tokens=[first]
        gap=[]
        for pos in range(self.e+1,self.e+4):
            x=self.step(self.embed[tokens[-1]],pos,EDIT)[0]
            scores,j=(x@self.embed.T).topk(2,dim=-1)
            tokens.append(j[:,0])
            gap.append(scores[:,0]-scores[:,1])
        return torch.stack(tokens,1),torch.stack(gap,1)

    def branches(self,q):
        _,f,_=self.collect(CLEAN)
        skip,g,ref=self.collect(EDIT)
        delta=g-f
        v=delta@q@q.T
        states={}
        prefix={}
        for k,y in zip(["F",*SOURCES],[f,g,f+v,f+(delta-v)],strict=True):
            x=Recover.step(self,skip+y,self.e,self.mem[:,:,:self.n],start=21)
            if k=="G":assert torch.equal(x,ref)
            states[k]=self.mem[21:24,:,:self.n,:,self.e].clone()
            prefix[k]=(x@self.embed.T).topk(2,dim=-1)[1][:,0]
        self.saved=states["F"]
        return states,prefix

    def run(self,q):
        states,prefix=self.branches(q)
        self.m20_hook=self.replay22
        runs=[]
        for k in SOURCES:
            obs=[self.later(prefix["G" if rule[0] else k],states[k],rule) for rule in plans().values()]
            runs.append(self.pack(obs))
        check=self.later(prefix["F"],states["F"],plans()["0"])
        self.m20_hook=None
        ids,gap=[np.stack(z,axis=1) for z in zip(*runs,strict=True)]
        assert np.array_equal(ids[:,0,[0,2,13,15]],ids[:,0,-4:])
        assert np.array_equal(ids[:,0,-4],ids[:,1,-4]) and np.array_equal(ids[:,0,-4],ids[:,2,-4])
        return dict(ids=ids,gap=gap,restore=check[0].cpu().numpy().astype("i4"))

@torch.inference_mode()
def main(experiment=Continuation,archive="after_m20"):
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
    sim=Continuation(m,a.device,Bank(m))
    demo=development()
    src=prefix(m,[f"{n}*{b}" for n,b in demo])
    sim.prepare(src,np.zeros((len(demo),64),dtype="f4"))
    train_x=sim.collect(CLEAN)[1].cpu().numpy()
    del sim,src
    basis=train(train_x)[0]["First8"].astype("f4")
    cases=test()
    ix={tuple(z):i for i,z in enumerate(cases)}
    rows=grid()
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        src=prefix(m,[f"{n}*{b}" for n,b in cases])
        v=src[16,1,:,1,3]
        sim=experiment(m,a.device,Bank(m))
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=cases,
                  train=demo,train_prefix=PROMPTS["original"],sites=SITES,methods=list(plans()),
                  sources=SOURCES,batch=a.batch,rows=rows)
        chunks=[]
        for start in range(0,len(rows),a.batch):
            use=rows[start:start+a.batch]
            ids=np.array([ix[n,b] for n,b,_ in use])
            diff=v[[ix[n,d] for n,b,d in use]]-v[ids]
            sim.prepare(src[:,:,ids],diff)
            chunks.append(sim.run(sim.tensor(basis)))
            print(archive,tag,start+len(use),len(rows),time.ctime(),torch.cuda.max_memory_reserved()/2**30,flush=True)
        if hasattr(sim,"extra"):meta.update(sim.extra)
        path=DATA/f"{archive}_{tag}.npz"
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,meta=json.dumps(meta),basis=basis,
                            **{k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]})
        temp.replace(path)
        del sim,src

if __name__=="__main__":main()
