"""Generate on common prefixes after two independent partial-product constructions."""
import argparse
from pathlib import Path
import time

import numpy as np
import torch

from agreement_design import GRID, LABELS, PROMPTS, panel, coefficients, index
from cutset import Full, default_weights
from eight import Generate, norm, rotary, attend
from replay_cutset import record
from settings import write
from upper_cpu import DIGEST, REV


class Queries(Generate):
    """Recompute all earlier states on the same generated answer prefix."""
    def allocate(self, n):
        return torch.empty((24,2,n,2,self.off+8,64),device=self.device)

    def step(self, mem, pos, ids, *, save=None, depth=None, intervene=None):
        x = self.embed[ids]
        for z,w in enumerate(self.layers):
            if z == depth:
                x = intervene(x)
            if save is not None:
                save[z].copy_(x)
            y = norm(x, w['input_layernorm.weight'])

            def project(kind):
                key = 'self_attn.'+kind+'_proj.'
                return (y @ w[key+'weight'].T + w[key+'bias']).reshape(len(x),-1,64)

            query = rotary(project('q'),self.cs[pos])
            mem[z,0,:,:,pos] = rotary(project('k'),self.cs[pos])
            mem[z,1,:,:,pos] = project('v')
            read = attend(query,mem[z,...,:pos+1,:])
            x = x + read @ w['self_attn.o_proj.weight'].T
            y = norm(x,w['post_attention_layernorm.weight'])
            gate = torch.nn.functional.silu(y @ w['mlp.gate_proj.weight'].T)
            x = x + (gate * (y @ w['mlp.up_proj.weight'].T)) @ w['mlp.down_proj.weight'].T
        if depth == 24:
            x = intervene(x)
        if save is not None:
            save[24].copy_(x)
        return x

    def peak(self,x):
        peak, top = (norm(x,self.gain) @ self.embed.T).topk(2,dim=-1)
        return top[:,0],peak[:,0]-peak[:,1]

    def grid(self, m):
        self.off = len(m.prefix)
        self.cs = [[self.tensor(a) for a in pair] for pair in m.cs]
        self.e = self.off+4
        mem = self.allocate(len(GRID))
        mem[..., :self.off, :] = self.tensor(m.fixed[..., :self.off, :])
        for i,ids in enumerate(zip(*[(15+n//10,15+n%10,9,15+b) for n,b in GRID])):
            self.step(mem,self.off+i,self.tensor(ids))
        self.cache = mem[..., :self.e, :].contiguous()
        self.states = torch.empty((25,11,len(GRID),896),device=self.device)
        base = []
        start = torch.full((len(GRID),),28,device=self.device)
        for step in range(4):
            x = self.step(mem,self.e+step,start if not step else base[-1][0],
                          save=self.states[:,0] if step == 0 else None)
            base.append(self.peak(x))
        for h in range(10):
            self.step(mem,self.e+1,torch.full_like(start,15+h),save=self.states[:,h+1])
        return self.pack(base)

    @staticmethod
    def pack(outputs):
        ids,gap = zip(*outputs)
        return record(torch.stack(ids,-1).cpu().numpy(),torch.stack(gap,-1).cpu().numpy())

    def run(self, depth, rows, ix, scale):
        # Initialize every variant from the same unchanged cache through R.
        n = len(rows)
        mem = self.allocate(n*len(LABELS))
        source = self.tensor([index(a,b) for a,b,d in rows]).repeat(len(LABELS))
        mem[..., :self.e, :] = self.cache.index_select(2,source)
        out, errors = [], []
        stats = []
        ids = torch.full((len(source),),28,device=self.device)

        def replace(x):
            first = len(out)==0
            valid = (ids>=15)&(ids<=24)
            h = torch.zeros_like(ids) if first else (ids-14).clamp(1,10)
            # All inputs contributing to one edit use the actual same
            # generated first digit, even when they ordinarily disagree.
            d = self.states[depth,h[:,None],ix]
            y = (d.double()*scale[...,None]).sum(1).float()
            if not first:
                y = torch.where(valid[:,None],y,x)
            errors.append((x-y.reshape_as(x)).abs().reshape(len(LABELS),n,-1)[0].max())
            if first:
                a,b,c,e,f,g = y.reshape(len(LABELS),n,-1).double()
                stats.extend([((i-j)**2).sum(-1) for i,j in [(a,b),(c,e),(f,g)]])
            return y

        for step in range(4):
            x = self.step(mem,self.e+step,ids,depth=depth if step<2 else None,intervene=replace)
            out.append(self.peak(x))
            ids = out[-1][0]
        data = self.pack(out)
        data['error'] = torch.stack(errors).tolist()
        data['squared'] = torch.stack(stats).tolist()
        return data


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag',choices=['dev',*PROMPTS])
    p.add_argument('--batch',type=int,default=112)
    p.add_argument('--weights',type=Path,default=default_weights())
    p.add_argument('--pilot',action='store_true')
    a = p.parse_args()
    tag = a.tag
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision('highest')
    prefix = PROMPTS['original' if tag=='dev' else tag]
    m = Full(a.weights,prefix)
    z = Queries(m,'cuda')
    rows = panel(tag)
    coords,weights = [z.tensor(v) for v in coefficients(rows)]
    meta = dict(tag=tag,sha256=DIGEST,revision=REV,torch=str(torch.__version__),
                numpy=np.__version__,batch=a.batch,prefix=prefix)
    data = dict(rows=rows,labels=list(LABELS),meta=meta,base=z.grid(m),layers={})
    print('grid', tag, time.ctime(),torch.cuda.max_memory_reserved()/2**30,flush=True)
    for layer in (range(25) if not a.pilot else (0,16,17,20,24)):
        pieces = []
        for j in range(0,len(rows),a.batch):
            part = rows[j:j+a.batch]
            inputs = [s[:,j:j+a.batch].reshape(len(LABELS)*len(part),-1) for s in (coords,weights)]
            obs = z.run(layer,part,*inputs)
            assert max(obs['error']) < .01
            pieces.append(obs)
            if a.pilot:
                break
        data['layers'][str(layer)] = pieces
        print(tag, layer, time.ctime(),torch.cuda.max_memory_reserved()/2**30,
              max(max(p['error']) for p in pieces),flush=True)
    if not a.pilot:
        write('agreement_'+tag,data)


if __name__ == '__main__':
    main()
