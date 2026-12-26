"""Transfer the same development-selected reads to two test layouts."""
import argparse
import time
from pathlib import Path
import numpy as np

from chain import Chain, Full, BACKGROUND, PROMPTS, default_weights
from choose import plans
from replay_chain import save
from settings import test, snapshot, write
from upper_cpu import DIGEST, REV


def run(tag,weights,batch,search):
    model=Full(weights,PROMPTS[tag])
    rows=test()
    jobs=list(plans(search["optimum"],search["chosen"]))
    names=[k for k,_,_ in jobs]
    assert len(set(names))==len(names)
    record=dict(meta=dict(sha256=DIGEST,revision=REV,numpy=np.__version__),
                batch=batch,rows=rows,prompt=PROMPTS[tag],jobs=jobs,results={})
    start=time.time()
    for background in BACKGROUND:
        branch=Chain(model,background)
        obs=record["results"][background]={}
        for off in range(0,len(rows),batch):
            part=rows[off:off+batch]
            data=branch.inputs(part)
            # A threshold can coincide with an earlier threshold or a named size.
            # Copy answers only when the exact settings are identical.
            seen={}
            for key,plan,edges in jobs:
                flag=(plan,tuple(edges))
                if flag not in seen:
                    seen[flag]=branch.decode(data,plan,edges=edges)
                save(obs,key,*seen[flag])
                if off==0:
                    print(tag,background,key,round(time.time()-start,1),flush=True)
            print(tag,background,off+len(part),round(time.time()-start,1),time.ctime(),flush=True)
    write("choice_"+tag,record)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",nargs="+",choices=PROMPTS)
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--batch",type=int,default=180)
    args=p.parse_args()
    source=snapshot("choose")
    for name in args.tag:
        run(name,args.weights,args.batch,source)
