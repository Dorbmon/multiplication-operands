"""Independent check of the M20 interventions using NumPy and a full design."""
from pathlib import Path
import argparse
import numpy as np

from cutset import Full, PROMPTS, prefix
from factorizations_plan import A,B,ADD,QUESTIONS,NAMES,build,categories
from settings import write
from upper_cpu import REV,DIGEST,default_weights,norm
from replay_cutset import record

SAMPLES=list(range(0,320,17))

class AtTwenty:
    def __init__(self,value=None,full=False):
        self.value=value
        self.full=full
    def head(self,z,pos,q,cache,h):return h
    def mlp(self,z,pos,w,u,f):
        if z==20:
            self.actual=f.copy()
            self.state=u+f
            if self.value is not None:
                return self.value-u if self.full else self.value
        return f

def predict(where):
    # Fit all 810 design rows at once, independently of the unit averaging
    # algorithm used in the main study. Solve the row-space problem by SVD.
    x=np.column_stack((np.kron(ADD,np.eye(10)),np.repeat(categories(A*B),10,axis=0)))
    mat=[]
    for k in SAMPLES:
        a,b=divmod(where[k//10],9)
        kept=np.repeat(((A!=a+1)|(B!=b+1))&((A!=b+1)|(B!=a+1)),10)
        ids=10*where[k//10]+k%10
        v=np.zeros(810)
        v[kept]=np.linalg.lstsq(x[kept].T,x[ids],rcond=1.e-11)[0]
        assert np.max(np.abs(v@x-x[ids]))<1.e-9 and v[ids]==0
        mat.append(v)
    return np.stack(mat)

def sample(m,where,mat):
    e=len(m.prefix)+4
    ids=(10*where[:,None]+np.arange(10)).ravel()[SAMPLES]
    src=prefix(m,[f"{n}*{b}" for n,b in QUESTIONS])
    mem=m.allocate(810)
    mem[...,:e-4,:]=m.fixed[...,:e-4,:]
    mem[...,e-4:e,:]=src
    get=AtTwenty()
    m.step(mem,e,np.full(810,28),path=get)
    result={}
    for label,trajectory in (("M20",get.actual),("S20",get.state)):
        v=(mat@trajectory).astype("f4")
        for k in ("ordinary","product"):
            path=AtTwenty(v if k=="product" else None,label=="S20")
            run=mem[:,:,ids].copy()
            tokens=np.full(len(ids),28)
            answers=[]
            gaps=[]
            for pos in range(e,e+4):
                logits=norm(m.step(run,pos,tokens,path=path if pos==e else None),m.gain)@m.embed.T
                tokens=logits.argmax(1)
                top=logits[np.arange(len(ids)),tokens].copy()
                logits[np.arange(len(ids)),tokens]=-np.inf
                answers.append(tokens)
                gaps.append(top-logits.max(1))
            result[label+"_"+k]=record(np.stack(answers,1),np.stack(gaps,1))
    return result

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,default=default_weights())
    a=p.parse_args()
    where=build()[0]
    mat=predict(where)
    m=Full(a.weights)
    results={}
    for tag,demo in PROMPTS.items():
        m.set_prefix(demo)
        results[tag]=sample(m,where,mat)
        print(tag,"done",flush=True)
    write("factorizations_cpu",dict(revision=REV,sha256=DIGEST,samples=SAMPLES,
                              numpy=np.__version__,results=results))

if __name__=="__main__":main()
