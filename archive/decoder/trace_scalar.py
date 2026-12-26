"""Trace the response of an M22 scalar to a change in the M20 output at E."""
import numpy as np
import torch

from after_m20 import Continuation,main,EDIT,SOURCES,plans,Recover
from eight import norm
from trace_plan import VARIANTS,choose,PARTS,CELL

class Trace(Continuation):
    def select(self):
        w=self.layers[22]
        self.proj=w["mlp.down_proj.weight"].T
        digit=(self.embed[15:25].double()*self.gain.double())@self.proj.T.double()
        scores=digit.cpu().numpy()
        cells,slopes=choose(scores)
        self.cells=cells
        self.extra=dict(cells=cells,components=list(PARTS),variants=VARIANTS,
                        scores=scores.tolist(),slopes=slopes[cells].tolist())

    def step(self,x,pos,rule,record=False):
        get=pos==self.e+1
        y,d,t=super().step(x,pos,rule,record or get)
        if get:
            # Recompute all M22 channels and require the exact recorded write.
            w=self.layers[22]
            skip=t["A22"][1]
            z=norm(skip,w["post_attention_layernorm.weight"])
            units=torch.nn.functional.silu(z@w["mlp.gate_proj.weight"].T)*(z@w["mlp.up_proj.weight"].T)
            assert torch.equal(units@self.proj,t["M22"][0])
            self.captured=(skip,units)
        return y,d,t

    def complete(self,x,lead):
        # Only block 23 at this query can have different keys and values.
        h=self.e+1
        z=Recover.step(self,x,h,self.mem[:,:,:self.n],start=23)
        tokens=[lead]
        gaps=[]
        for pos in range(h,h+3):
            if pos!=h:z=self.step(self.embed[tokens[-1]],pos,EDIT)[0]
            logits=z@self.embed.T
            if pos==h:digits=logits[:,15:25].clone()
            scores,j=logits.topk(2,dim=-1)
            tokens.append(j[:,0])
            gaps.append(scores[:,0]-scores[:,1])
        return torch.stack(tokens,1),torch.stack(gaps,1),digits

    def cross(self,start,other,lead,variants=VARIANTS):
        a,u=start
        b,v=other
        seq=[]
        for key in variants:
            if key.isdigit():
                s=int(key)
                skip=b if s&1 else a
                r=(v if s&4 else u).clone()
                r[:,CELL]=(v if s&2 else u)[:,CELL]
            else:
                cell=self.cells[int(key[-1])]
                restore=key.startswith("omit")
                skip=b if restore else a
                r=(v if restore else u).clone()
                r[:,cell]=(u if restore else v)[:,cell]
            seq.append(self.complete(skip+r@self.proj,lead))
        return [torch.stack(t,dim=1) for t in zip(*seq,strict=True)]

    def run(self,q):
        if not hasattr(self,"cells"):self.select()
        states,prefix=self.branches(q)
        lead=prefix["G"]
        mem=self.mem[:23,:,:self.n,:,self.e+1]
        self.m20_hook=self.replay22
        seq0,margin0=self.later(lead,states["F"],plans()["0"])
        start=self.captured
        fixed=mem.clone()
        trials=[]
        responses=[start[1][:,self.cells]]
        for k in SOURCES:
            self.m20_hook=self.replay22
            seq,gap=self.later(lead,states[k],plans()["first"])
            end=self.captured
            self.m20_hook=None
            # From now on all earlier cache entries at E are the F versions.
            assert torch.equal(mem,fixed)
            assert torch.equal(self.mem[21:24,:,:self.n,:,self.e],self.saved)
            ids,delta,scores=self.cross(start,end,lead)
            for j,ref,g in ((0,seq0,margin0),(7,seq,gap)):
                assert torch.equal(ids[:,j],ref) and torch.equal(delta[:,j],g)
            trials.append((ids,delta,scores))
            responses.append(end[1][:,self.cells])
        ids,gap,digits=[torch.stack(t,dim=1).cpu().numpy() for t in zip(*trials,strict=True)]
        return dict(ids=ids.astype("i4"),gap=gap,digits=digits,
                    activations=torch.stack(responses,dim=1).cpu().numpy())

if __name__=="__main__":main(Trace,"trace_scalar")
