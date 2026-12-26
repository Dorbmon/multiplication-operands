"""Free generation using coefficients that annihilate any code of the answer."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cutset import Full,PROMPTS,prefix
from factorizations import Recover
from balance_plan import plan,steps,SITES,NAMES,QUESTIONS,STAGES
from upper_cpu import REV,DIGEST,default_weights
from settings import DATA

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",choices=list(PROMPTS))
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    d=plan()
    ids,_,labels,_,w=d
    m=Full(a.weights)
    engine=Recover(m,a.device)
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        src=prefix(m,[f"{n}*{b}" for n,b in QUESTIONS])
        engine.prepare(m,src)
        del src
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=QUESTIONS,
                  ids=ids.tolist(),sites=SITES,methods=NAMES,labels=labels,stages=STAGES)
        output={k:[] for k in ("ids","gap","err","length","full")}
        for site in STAGES:
            x=engine.observed[site].cpu().numpy()
            values,err,l,f=steps(x,d,site in SITES)
            for key,v in zip(("err","length","full"),(err,l,f),strict=True):output[key].append(v)
            if site in SITES:
                seq,gap=engine.generate(site,values,ids)
                output["ids"].append(seq)
                output["gap"].append(gap)
                print("balance",tag,site,time.ctime(),torch.cuda.max_memory_reserved()/2**30,flush=True)
        path=DATA/f"balance_{tag}.npz"
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,meta=json.dumps(meta),weights=w,**{k:np.stack(v) for k,v in output.items()})
        temp.replace(path)
        engine.cache=None
        engine.observed.clear()
        engine.skip.clear()

if __name__=="__main__":main()
