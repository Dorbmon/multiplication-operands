"""Use all seven output maps on the same multiplier signal under free generation."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from common import Compare,magnitude
from cutset import Bank,Full,PROMPTS,prefix
from redirect_plan import maps,plans
from replay_cutset import digest
from replay_full import grid
from settings import DATA,test
from upper_cpu import REV,DIGEST,default_weights

class Redirect(Compare):
    def __init__(self,m,device,bank):
        super().__init__(m,device,bank)
        w=m.layers[16]["self_attn.o_proj.weight"]
        self.group=w.reshape(896,14,64)[:,7:,:].transpose(1,0,2).copy()
        self.send={k:self.tensor(z.T.astype("f4")) for k,z in maps(self.group).items()}

    def prepare(self,background,diff):
        super().prepare(background,diff)
        self.directions={k:self.dv@w for k,w in self.send.items()}

    def shift(self,weights,rule):
        h,how=rule.name,rule.how
        prob=weights[:,7:,self.e-1]
        a,b=prob[:,:1],prob[:,1:2]
        pair=a*self.base[7]+b*self.base[8]
        raw=magnitude(pair)
        if h=="base":
            change=torch.zeros_like(pair)
        elif h=="pair":
            change=pair
        elif how=="native":
            change=prob[:,int(h)-7:int(h)-6]*self.directions[h]
        else:
            change=(a+b)*self.directions[h]
            if how in ("equal","negative"):
                change=change*(raw/magnitude(change).clamp_min(1.e-20))
                if how=="negative":change=-change
        final=change-pair if rule.ordinary else change
        profile=torch.cat((prob,raw,magnitude(change),magnitude(final)),1)
        return final,profile

def evaluate(sim,cache,tag,ordinary,batch,pilot):
    opts=plans(ordinary)
    ix={tuple(q):i for i,q in enumerate(test())}
    v=cache[16,1,:,1,3]
    rows=test() if ordinary else grid()
    records=[]
    for j in range(0,len(rows),batch):
        part=rows[j:j+batch]
        ids=np.array([ix[n,b] for n,b,*_ in part])
        change=(v[ids]-sim.bank.constant[16,1,1,3] if ordinary
                else v[[ix[n,d] for n,b,d in part]]-v[ids])
        sim.prepare(cache[:,:,ids],change)
        result=[sim.generate(rule) for rule in opts.values()]
        chunk={}
        for k,values in zip(("ids","gap","profile"),zip(*result,strict=True),strict=True):
            x=torch.stack(values,1).cpu().numpy()
            # Store all verdicts. At E the input is identical across all
            # branches, so one set of coefficients suffices for all rules.
            if k=="profile":
                assert np.allclose(x[:,:,0,:8],x[:,:1,0,:8])
                chunk["alpha"]=x[:,0,0,:7].copy()
                x=x[:,:,:,7:]
            chunk[k]=x.astype("i4") if k=="ids" else x
        records.append(chunk)
        print("redirect",tag,len(opts),j+len(part),len(rows),time.ctime(),
              torch.cuda.max_memory_reserved()/2**30,flush=True)
        if pilot:break
    return {k:np.concatenate([c[k] for c in records]) for k in records[0]}

@torch.inference_mode()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs",nargs="+",choices=list(PROMPTS))
    p.add_argument("--weights",type=Path,default=default_weights())
    p.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    p.add_argument("--batch",type=int,default=320)
    p.add_argument("--pilot-dir",type=Path,default=None)
    a=p.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    m=Full(a.weights)
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        bank=Bank(m)
        sim=Redirect(m,a.device,bank)
        cache=prefix(m,[f"{n}*{b}" for n,b in test()])
        meta=dict(tag=tag,prefix=PROMPTS[tag],sha256=DIGEST,revision=REV,torch=str(torch.__version__),
                  numpy=np.__version__,device=a.device,batch=a.batch,source=digest(cache),
                  mean=digest(bank.constant),right=digest(bank.right),swap=list(plans(False)),
                  ordinary=list(plans(True)),rows=grid(),questions=test())
        out=dict(meta=json.dumps(meta),group=sim.group)
        for ordinary,label in ((True,"ordinary"),(False,"swap")):
            record=evaluate(sim,cache,tag,ordinary,a.batch,a.pilot_dir is not None)
            out.update({label+"_"+k:v for k,v in record.items()})
        del sim
        path=(a.pilot_dir or DATA)/f"redirect_{tag}.npz"
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,**out)
        tmp.replace(path)

if __name__=="__main__":main()
