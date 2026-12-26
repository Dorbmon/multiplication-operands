"""Separate the final attention and MLP responses to M22 channel 3533."""
import time

import torch

from digit_space import Recover
from eight import norm
from envelope import CELL, Sweep, main


class Paths(Sweep):
    def run(self, model, dev, targets):
        self.select()
        values, _, _, _ = self.ordinary(model, dev)
        base, reference, residual, out = self.ordinary(model, targets)
        values = torch.cat([values,base])
        skip, channels = self.captured
        channels = channels.clone()
        mem = self.mem[:,:,:self.n]
        self.skip, self.observed = {}, {}
        def both():
            x = skip + channels @ self.proj
            z = Recover.step(self,x,self.e+1,mem,start=23,capture=True)
            return x,self.skip[23],self.observed["M23"],z
        x0,a0,m0,z0 = both()
        assert torch.equal(z0,out) and torch.equal(a0+m0,residual)
        # Recover the attention write itself from the independent full
        # trace, without subtracting residual vectors in float32.
        from digit_space import CLEAN
        again,_,trace = self.step(self.embed[reference[:,0]],self.e+1,CLEAN,True)
        att0 = trace["A23"][0]
        assert torch.equal(again,z0) and torch.equal(x0+att0,a0)
        w = self.layers[23]
        def mlp(x):
            y = norm(x,w["post_attention_layernorm.weight"])
            g = torch.nn.functional.silu(y@w["mlp.gate_proj.weight"].T)
            return (g*(y@w["mlp.up_proj.weight"].T))@w["mlp.down_proj.weight"].T
        assert torch.equal(mlp(a0),m0)
        peaks, gaps = [], []
        for k,value in enumerate(values):
            channels[:,CELL] = value
            x,a,m,full = both()
            frozen = x+att0
            # Both restored, only attention responds, only MLP responds,
            # attention reaches MLP but not the skip, both respond.
            states = (frozen+m0, a+m0, frozen+mlp(frozen), frozen+m, a+m)
            top, margins = [], []
            for q,r in enumerate(states):
                z = norm(r,self.gain)
                if q==4:
                    assert torch.equal(z,full)
                scores,ids = (z @ self.embed.T).topk(2,dim=-1)
                top.append(ids)
                margins.append(scores[:,0]-scores[:,1])
            peaks.append(torch.stack(top,1))
            gaps.append(torch.stack(margins,1))
            if k%128==0:
                print("Block 23",k,len(values),time.ctime(),flush=True)
        choices = torch.stack(peaks,1)
        idx = torch.arange(len(targets),device=self.device)
        assert torch.all(choices[idx,len(dev)+idx,:,0]==reference[:,1,None])
        return dict(values=values.cpu().numpy(), top=choices.cpu().numpy().astype("i4"),
                    gap=torch.stack(gaps,1).cpu().numpy())


if __name__=="__main__":
    main(Paths,"lastpaths")
