"""Run the separate left and right computation from the weights on the CPU."""
import argparse
import time
from pathlib import Path

import numpy as np

from chain import Chain, BACKGROUND, PLANS, PROMPTS, Full, default_weights
from settings import test, write
from upper_cpu import DIGEST, REV


def save(store,field,ids,gap,*_):
    obs=store.setdefault(field,dict(ids=[],gap=[]))
    obs["ids"].extend(ids.tolist())
    obs["gap"].extend(gap.tolist())


def run(path,batch,tag):
    rows=test()
    assert len(rows)==539
    model=Full(path,PROMPTS[tag])
    obj=dict(meta=dict(numpy=np.__version__,sha256=DIGEST,revision=REV,batch=batch),
             demonstrations=PROMPTS[tag],rows=rows,plans=PLANS,conditions={},examples={})
    for off in range(0,len(rows),batch):
        part=rows[off:off+batch]
        save(obj,"native",*model.prompt(part).run())
    for b in BACKGROUND:
        now=time.time()
        line=Chain(model,b)
        obs=obj["conditions"][b]={}
        examples=obj["examples"][b]={}
        check=line.inputs([(34,6)])
        for right in ["6666","3666","6366","6636","6663","3333"]:
            save(examples,right,*line.decode(check,right_at=right))
        ordinary=line.fixed.run()[0]
        for off in range(0,len(rows),batch):
            part=rows[off:off+batch]
            source=line.inputs(part)
            for plan in PLANS:
                ids,gap,_=line.decode(source,plan)
                if plan=="constant":
                    assert np.array_equal(ids,np.broadcast_to(ordinary,ids.shape))
                save(obs,plan,ids,gap)
                if off==0:
                    print(b,plan,round(time.time()-now,2),flush=True)
            print(tag,b,off+len(part),round(time.time()-now,2),time.ctime(),flush=True)
    write("chain_"+tag,obj)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("tag",nargs="+",choices=PROMPTS)
    p.add_argument("--batch",type=int,default=180)
    p.add_argument("--weights",type=Path,default=default_weights())
    a=p.parse_args()
    for tag in a.tag:
        run(a.weights,a.batch,tag)


if __name__=="__main__":main()
