"""Sweep actual values of one activation at the tens digit in Qwen2.5."""
import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from cutset import Bank, Full, PROMPTS, prefix
from digit_space import CLEAN, DATA, DIGEST, REV, Recover, default_weights, development, test
from trace_scalar import CELL, Trace


def questions(group):
    return [[n, b] for n, b in group if n*b >= 100]


class Sweep(Trace):
    def ordinary(self, model, rows):
        source = prefix(model, [f"{n}*{b}" for n,b in rows])
        self.prepare(source, np.zeros((len(rows),64), dtype="f4"))
        lead = (self.collect(CLEAN)[2] @ self.embed.T).topk(2,dim=-1).indices[:,0]
        out, _, trace = self.step(self.embed[lead], self.e+1, CLEAN, True)
        second = (out @ self.embed.T).topk(2,dim=-1).indices[:,0]
        before_norm = trace["M23"][1]
        scalar = self.captured[1][:,CELL].clone()
        return scalar, torch.stack([lead,second],1), before_norm, out

    def run(self, model, dev, targets):
        self.select()
        values, examples, _, _ = self.ordinary(model, dev)
        base, reference, residual, out = self.ordinary(model, targets)
        values = torch.cat([values,base])
        # Last call to ordinary() populated the cache of the recipients.
        # Only the block 23 entries at this query are overwritten.
        skip, channels = self.captured
        channels = channels.clone()
        readout = self.embed[15:25].double() * self.gain.double()
        intercept = residual.double() @ readout.T
        direction = readout @ self.proj[CELL].double()
        inv = torch.rsqrt(residual.double().square().mean(1)+1.e-6)
        assert torch.allclose(intercept*inv[:,None],out.double() @ self.embed[15:25].double().T,
                              atol=1e-5,rtol=1e-5)
        def later():
            state = skip + channels @ self.proj
            return Recover.step(self,state,self.e+1,self.mem[:,:,:self.n],start=23)
        assert torch.equal(out,later())
        winners, gaps, digits = [], [], []
        idx = torch.arange(len(targets),device=self.device)
        for k,value in enumerate(values):
            channels[:,CELL] = value
            z = later()
            scores = z @ self.embed.T
            top, best = scores.topk(2,dim=-1)
            winners.append(best[:,0].clone())
            gaps.append(top[:,0]-top[:,1])
            digits.append(scores[:,15:25].clone())
            if k%128 == 0:
                print("M22",k, len(values),time.ctime(),flush=True)
        winners = torch.stack(winners,1)
        assert torch.equal(winners[idx,len(dev)+idx],reference[:,1])
        result = dict(first=torch.cat([examples,reference]),values=values,intercept=intercept,
                      direction=direction,inv=inv,winners=winners,gap=torch.stack(gaps,1),
                      digits=torch.stack(digits,1))
        return {k:x.cpu().numpy().astype("i4") if x.dtype==torch.long else x.cpu().numpy()
                for k,x in result.items()}


@torch.inference_mode()
def main(simulator=Sweep, name="envelope"):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs",nargs="+",choices=list(PROMPTS))
    parser.add_argument("--weights",type=Path,default=default_weights())
    parser.add_argument("--device",choices=["cuda","cpu"],default="cuda")
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.set_float32_matmul_precision("highest")
    model = Full(args.weights)
    dev, targets = questions(development()), questions(test())
    assert (len(dev),len(targets))==(210,398)
    for tag in args.runs:
        model.set_prefix(PROMPTS[tag])
        sim = simulator(model,args.device,Bank(model))
        results = sim.run(model,dev,targets)
        meta = dict(tag=tag, prefix=PROMPTS[tag], revision=REV, sha256=DIGEST,
                    numpy=np.__version__, torch=str(torch.__version__), device=args.device,
                    dev=dev, questions=targets, cell=CELL)
        path = DATA/f"{name}_{tag}.npz"
        tmp = path.with_suffix(".tmp.npz")
        np.savez_compressed(tmp,meta=json.dumps(meta),**results)
        tmp.replace(path)
        print(path, time.ctime(),flush=True)
        del sim


if __name__=="__main__":
    main()
