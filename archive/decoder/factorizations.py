"""Predict a write while withholding both orders of an entire digit pair."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch

from cutset import Full,PROMPTS,prefix
from eight import Generate,attend,norm,rotary
from factorizations_plan import build,interpolate,QUESTIONS,STAGES,ACTIVE,NAMES
from replay_cutset import digest
from settings import DATA
from upper_cpu import REV,DIGEST,default_weights

def statistics(x,coef):
    y=x.astype("f8",copy=False).reshape(81,10,-1)
    shift=y-y.mean((0,1),keepdims=True)
    mean=shift.mean(1)
    dev=(shift-mean[:,None]).reshape(81,-1)
    gram=np.stack((mean@mean.T,dev@dev.T/10))
    pred=interpolate(y,coef)
    err=((pred-pred[:1])**2).sum(2).reshape(len(coef),-1,10).mean(2)
    return gram,err,pred.astype("f4")

class Recover(Generate):
    def prepare(self,model,source):
        self.off=len(model.prefix)
        self.e=self.off+4
        self.cs=[[self.tensor(x) for x in p] for p in model.cs]
        self.cache=torch.empty((24,2,810,2,self.e+4,64),device=self.device)
        self.cache[...,:self.off,:]=self.tensor(model.fixed[...,:self.off,:])
        self.cache[...,self.off:self.e,:]=self.tensor(source)
        self.observed={}
        self.skip={}
        ids=torch.full((810,),28,device=self.device,dtype=torch.long)
        self.step(self.embed[ids],self.e,self.cache,capture=True)
        assert list(self.observed)==STAGES

    def step(self,x,pos,mem,start=0,capture=False):
        for z in range(start,24):
            w=self.layers[z]
            y=norm(x,w["input_layernorm.weight"])
            def project(kind):
                name="self_attn."+kind+"_proj."
                return (y@w[name+"weight"].T+w[name+"bias"]).reshape(len(x),-1,64)
            q=rotary(project("q"),self.cs[pos])
            mem[z,0,:,:,pos]=rotary(project("k"),self.cs[pos])
            mem[z,1,:,:,pos]=project("v")
            h=attend(q,mem[z,...,:pos+1,:])
            x=x+h@w["self_attn.o_proj.weight"].T
            y=norm(x,w["post_attention_layernorm.weight"])
            g=torch.nn.functional.silu(y@w["mlp.gate_proj.weight"].T)
            f=(g*(y@w["mlp.up_proj.weight"].T))@w["mlp.down_proj.weight"].T
            if capture:
                self.skip[z]=x
                self.observed["M"+str(z)]=f
                self.observed["S"+str(z)]=x+f
            x=x+f
        return norm(x,self.gain)

    def generate(self,name,steps,ids):
        z=int(name[1:])
        idx=self.tensor(ids)
        values=self.tensor(steps)
        if name[0]=="M":
            values=values+self.skip[z].index_select(0,idx)
        assert torch.equal(values[0],self.observed["S"+str(z)].index_select(0,idx))
        mem=self.cache.index_select(2,idx)
        # All keys and values up to and including block z at E remain
        # unchanged. Deeper E entries and answer positions are overwritten
        # before being read on each new trajectory.
        records=[]
        for y in values:
            chosen=[]
            diffs=[]
            for pos in range(self.e,self.e+4):
                a=self.step(y,pos,mem,start=z+1 if pos==self.e else 0)
                scores,tokens=(a@self.embed.T).topk(2,dim=-1)
                y=self.embed[tokens[:,0]]
                chosen.append(tokens[:,0])
                diffs.append(scores[:,0]-scores[:,1])
            records.append((torch.stack(chosen,1),torch.stack(diffs,1)))
        seq,margin=[torch.stack(t).cpu().numpy() for t in zip(*records,strict=True)]
        return seq.astype("i4"),margin

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",choices=list(PROMPTS))
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--pilot-dir",type=Path,default=None)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    where,groups,labels,legal,coef,perms=build()
    ids=(where[:,None]*10+np.arange(10)).ravel()
    m=Full(a.weights)
    engine=Recover(m,a.device)
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        src=prefix(m,[f"{n}*{b}" for n,b in QUESTIONS])
        engine.prepare(m,src)
        del src
        stages=["M20","S20"] if a.pilot_dir else ACTIVE
        use=np.arange(0,len(ids),17) if a.pilot_dir else np.arange(len(ids))
        cnt=7 if a.pilot_dir else len(coef)
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=QUESTIONS,
                  ids=ids[use].tolist(),stages=STAGES,active=stages,methods=NAMES[:cnt],
                  coefficients=digest(coef),permutations=perms)
        gram,err,answers,gaps=[],[],[],[]
        for name in STAGES:
            g,e,v=statistics(engine.observed[name].cpu().numpy(),coef)
            gram.append(g)
            err.append(e)
            if name not in stages:continue
            emitted,delta=engine.generate(name,v[:cnt,use],ids[use])
            answers.append(emitted)
            gaps.append(delta)
            print("factorizations",tag,name,len(answers),len(stages),time.ctime(),
                  torch.cuda.max_memory_reserved()/2**30,flush=True)
        path=(a.pilot_dir or DATA)/f"factorizations_{tag}.npz"
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,meta=json.dumps(meta),gram=np.stack(gram),err=np.stack(err),
                            ids=np.stack(answers),gap=np.stack(gaps))
        temp.replace(path)
        engine.cache=None
        engine.observed.clear()
        engine.skip.clear()

if __name__=="__main__":main()
