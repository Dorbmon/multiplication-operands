"""Find low-error sets of block 16 reads using projected head outputs only."""
import argparse
from pathlib import Path
import time

import numpy as np

from chain import ALL, FOUR, BACKGROUND, PROMPTS, Chain, Full, default_weights
from settings import development, write
from upper_cpu import DIGEST, REV

FRACTIONS={"p90":.90,"p95":.95,"p99":.99,"p999":.999}


def unpack(masks):
    return [(h,role) for h,m in enumerate(masks) for i,role in enumerate("TUR") if m & (1<<i)]


def solve(errors):
    """Multiple-choice knapsack with eight options in each of fourteen groups."""
    assert errors.shape==(14,8) and errors.min()>=0 and (errors[:,7]==0).all()
    prev=[(0.,())]
    for h,row in enumerate(errors):
        nxt=[]
        for size in range(3*(h+1)+1):
            nxt.append(min((prev[size-j.bit_count()][0]+float(v),prev[size-j.bit_count()][1]+(j,))
                            for j,v in enumerate(row) if 0<=size-j.bit_count()<len(prev)))
        prev=nxt
    for i,(cost,masks) in enumerate(prev):
        assert len(unpack(masks))==i
        assert np.isclose(cost,errors[np.arange(14),masks].sum())
    assert prev[0][0]>0 and prev[-1][0]==0
    fraction=np.array([1-cost/prev[0][0] for cost,m in prev])
    chosen={label:int(np.flatnonzero(fraction>=t)[0]) for label,t in FRACTIONS.items()}
    chosen.update(best4=4,best6=6)
    return prev,chosen


def sets(prev,chosen):
    return {k:unpack(prev[n][1]) for k,n in chosen.items()}


def plans(prev,chosen):
    """Name, downstream and source rule, allowed operand connections."""
    choice=sets(prev,chosen)
    best=choice["p95"]
    complement=[e for e in ALL if e not in best]
    for k,edges in choice.items():
        yield k,"selected",edges
        yield k+"_live","live",edges
    yield "all_six","selected",ALL
    yield "other","selected",complement
    yield "other_live","live",complement
    for edit in ("cut","no20","only20","six_lower","no22","none_later","rest"):
        yield edit,edit,best
    for i,role in best:
        yield f"omit_{i}{role}","selected",[q for q in best if q!=(i,role)]
    yield "old_left","selected",[e for e in FOUR if e[1]!="R"]+[e for e in best if e[1]=="R"]
    yield "old_right","selected",[e for e in best if e[1]!="R"]+[e for e in FOUR if e[1]=="R"]


class Collect:
    def __init__(self,model):
        w=model.layers[16]["self_attn.o_proj.weight"].astype(np.float64)
        w=w.reshape(896,14,64).transpose(1,0,2)
        self.gram=w.transpose(0,2,1)@w
        self.columns=w
        self.terms=[]
        self.checks=[]
        self.calls=0

    def __call__(self,path,pos,q,cache,h):
        assert path.plan=="all" and tuple(path.edges)==ALL
        # Replace all heads' addressed entries at once for each of the
        # eight position subsets. Queries and attention denominators are live.
        t=pos-path.positions["R"]-1
        assert t==len(self.terms)
        native=cache[16,:,:len(q),:,:pos+1]
        heads=[]
        for subset in range(8):
            bank=native.copy()
            for i,role in enumerate("TUR"):
                if subset & (1<<i):
                    bank[:,:,:,path.positions[role]]=path.source[role]
            k,v=bank
            score=(q.reshape(len(q),2,7,64)@k.swapaxes(-2,-1))*np.float32(.125)
            a=np.exp(score-score.max(-1,keepdims=True))
            a/=a.sum(-1,keepdims=True)
            heads.append((a@v).reshape(len(q),14,64))
        maximum=float(np.max(np.abs(heads[-1]-h)))
        assert maximum<2e-5,maximum
        self.checks.append(maximum)
        e=np.stack(heads,axis=0).astype(np.float64)
        diff=(e-e[-1]).transpose(2,0,1,3).reshape(14,-1,64)
        # Quadratic form in the exact native output columns per head.
        error=((diff@self.gram)*diff).sum(-1).reshape(14,8,-1)
        direct=((diff[:,::19]@self.columns.transpose(0,2,1))**2).sum(-1)
        assert np.allclose(error.reshape(14,-1)[:,::19],direct,rtol=1e-10,atol=1e-12)
        self.terms.append(error.sum(2))
        self.calls+=len(q)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--weights",type=Path,default=default_weights())
    a=p.parse_args()
    batch=131
    m=Full(a.weights)
    rows=development()
    obj=dict(meta=dict(sha256=DIGEST,revision=REV,numpy=np.__version__),batch=batch,
             rows=rows,prompt=PROMPTS["original"],backgrounds={})
    total=np.zeros((14,8))
    for k in BACKGROUND:
        c=Chain(m,k)
        o=obj["backgrounds"][k]=dict(parts=[])
        for n in range(0,len(rows),batch):
            part=rows[n:n+batch]
            measure=Collect(m)
            ids,gap,_=c.decode(c.inputs(part,extras=False),"all",observe=measure)
            assert measure.calls==4*len(part)
            score=np.stack(measure.terms)
            assert score.shape==(4,14,8)
            total+=score.sum(0)
            o["parts"].append(dict(ids=ids.tolist(),errors=score.tolist(),checks=measure.checks))
            print(k,n,max(measure.checks),time.ctime(),flush=True)
    prev,chosen=solve(total)
    obj.update(optimum=prev,chosen=chosen)
    print(chosen,sets(prev,chosen))
    write("choose",obj)


if __name__=="__main__":main()
