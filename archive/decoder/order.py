"""Which of two opposing operand changes orders the signal at M22?"""
import argparse,json,time
from pathlib import Path
import numpy as np
import torch

from cutset import Full,PROMPTS,prefix,Bank
from order_plan import pairs,MASKS
from digit_space import CLEAN,test,REV,DIGEST,DATA,default_weights,Recover
from trace_scalar import Trace,plans

class Ordering(Trace):
    def exchange(self,values):
        skip,f,base=self.collect(CLEAN)
        self.saved=self.mem[21:24,:,:self.n,:,self.e].clone()
        lead=(base@self.embed.T).topk(2,dim=-1)[1][:,0]
        # Recompute the recipient at E from the point of insertion.
        recovered=Recover.step(self,skip+f,self.e,self.mem[:,:,:self.n],start=21)
        assert torch.equal(base,recovered)
        Recover.step(self,skip+values,self.e,self.mem[:,:,:self.n],start=21)
        donor=self.mem[21:24,:,:self.n,:,self.e].clone()
        self.m20_hook=self.replay22
        # later() uses the same code as the two-head edit with an identically
        # zero value difference so that all H7 and H8 contributions stay intact.
        assert not torch.count_nonzero(self.dv)
        seq0,margin0=self.later(lead,self.saved,plans()["0"])
        start=self.captured
        before=self.mem[:23,:,:self.n,:,self.e+1].clone()
        seq1,margin1=self.later(lead,donor,plans()["first"])
        end=self.captured
        self.m20_hook=None
        assert torch.equal(self.mem[:23,:,:self.n,:,self.e+1],before)
        assert torch.equal(self.mem[21:24,:,:self.n,:,self.e],self.saved)
        ids,gap,scores=self.cross(start,end,lead,MASKS)
        for j,seq,delta in [(0,seq0,margin0),(-1,seq1,margin1)]:
            assert torch.equal(ids[:,j],seq) and torch.equal(gap[:,j],delta)
        acts=torch.stack([s[1][:,self.cells] for s in (start,end)],1)
        return dict(ids=ids.cpu().numpy().astype("i4"),gap=gap.cpu().numpy(),
                    digits=scores.cpu().numpy(),activations=acts.cpu().numpy())

@torch.inference_mode()
def main():
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument("runs",nargs="+",choices=list(PROMPTS))
    arg.add_argument("--weights",type=Path,default=default_weights())
    arg.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    arg.add_argument("--batch",type=int,default=320)
    a=arg.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    m=Full(a.weights)
    questions=test()
    ordered=pairs()
    ix=np.array(ordered)
    src=ix.reshape(-1)
    dst=ix[:,::-1].reshape(-1)
    for tag in a.runs:
        m.set_prefix(PROMPTS[tag])
        bank=prefix(m,[f"{n}*{b}" for n,b in questions])
        sim=Ordering(m,a.device,Bank(m))
        sim.select()
        def load(idx):
            sim.prepare(bank[:,:,idx],np.zeros((len(idx),64),dtype="f4"))
        writes=[]
        for i in range(0,len(questions),a.batch):
            load(np.arange(i,min(len(questions),i+a.batch)))
            writes.append(sim.collect(CLEAN)[1])
        values=torch.cat(writes)
        meta=dict(revision=REV,sha256=DIGEST,tag=tag,prefix=PROMPTS[tag],device=a.device,
                  torch=str(torch.__version__),numpy=np.__version__,questions=questions,
                  batch=a.batch,pairs=ordered,cells=sim.cells,masks=list(MASKS))
        chunks=[]
        for i in range(0,len(src),a.batch):
            load(src[i:i+a.batch])
            chunks.append(sim.exchange(values[dst[i:i+a.batch]]))
            if (i//a.batch)%8==0 or i+a.batch>=len(src):
                print("order",tag,i+sim.n,len(src),time.ctime(),torch.cuda.max_memory_reserved()/2**30,flush=True)
        path=DATA/f"order_{tag}.npz"
        tmp=path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,meta=json.dumps(meta),
                            **{k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]})
        tmp.replace(path)
        del sim,bank

if __name__=="__main__":main()
