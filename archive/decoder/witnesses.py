"""Change the pair that supplies a correction at a fixed decoder site."""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch
from cutset import Full,PROMPTS,prefix
from factorizations import Recover
from factorizations_plan import QUESTIONS
from witnesses_plan import plan,shifts,METHODS,SITES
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
    ids,_,labels,_,source,same,_=d
    m=Full(a.weights)
    engine=Recover(m,a.device)
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        src=prefix(m,[f"{n}*{b}" for n,b in QUESTIONS])
        engine.prepare(m,src)
        del src
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=QUESTIONS,
                  ids=ids.tolist(),sites=SITES,methods=METHODS,labels=labels,
                  source=source.tolist(),same=same.tolist())
        answers,gaps=[],[]
        for site in SITES:
            x=engine.observed[site].cpu().numpy()
            for name,values in shifts(x,d):
                seq,gap=engine.generate(site,values,ids)
                answers.append(seq)
                gaps.append(gap)
                print("witnesses",tag,site,name,len(answers),10,time.ctime(),
                      torch.cuda.max_memory_reserved()/2**30,flush=True)
        path=DATA/f"witnesses_{tag}.npz"
        temp=path.with_suffix(".tmp.npz")
        np.savez_compressed(temp,meta=json.dumps(meta),ids=np.stack(answers),gap=np.stack(gaps))
        temp.replace(path)
        engine.cache=None
        engine.observed.clear()
        engine.skip.clear()

if __name__=="__main__":main()
