"""Fit complementary projections on true development histories."""
import hashlib
import time
import numpy as np
import torch
import torch.nn.functional as F
from split_plan import ROOT, DATA, SPECS, SEEDS, BATCH, STEPS, RATE, name, cases
from split_engine import Suffix, orthogonal, setup, metadata, archive
from recent.batches import Resume

def checksum():
    h=hashlib.sha256()
    for f in ('factor_split/split_plan','factor_split/split_engine','factor_split/optimize',
              'circuit/engine','circuit/circuit_test','circuit/grid','sparse/sparsity'):
        h.update((ROOT.parent/(f+'.py')).read_bytes())
    return h.hexdigest()

def fit(t,span,spec,seed):
    rng=torch.Generator(device='cuda').manual_seed(seed)
    dims=SPECS[spec]
    x=torch.randn(dims,device='cuda',generator=rng)*dims[-2]**-.5
    x.requires_grad_(True)
    q0=orthogonal(x.detach(),span)
    check0=t.comparison(q0)
    adam=torch.optim.Adam([x],lr=RATE)
    # Keep assignments identical even if different basis shapes are used.
    assignments=torch.as_tensor(np.random.default_rng(seed).integers(0,t.n,(STEPS,BATCH)),device='cuda')
    record=[]
    for j,ix in enumerate(assignments):
        if j==192:adam.param_groups[0]['lr']*=.2
        adam.zero_grad(set_to_none=True)
        logits=t.logits(ix,orthogonal(x,span))
        wanted=t.labels[ix].flatten(0,1)
        loss=F.cross_entropy(logits.flatten(0,1),wanted.flatten()-15)
        loss.backward()
        record.append(torch.stack([loss.detach(),x.grad.detach().norm(),(logits.argmax(-1)+15==wanted).float().mean()]))
        adam.step()
    q1=orthogonal(x.detach(),span)
    train=torch.stack(record)
    assert train.isfinite().all()
    check1=t.comparison(q1)
    return dict(initial=q0.tolist(),final=q1.tolist(),before=check0,after=check1,history=train.tolist())

def main():
    torch.set_float32_matmul_precision('highest')
    s,table,span=setup()
    rows=cases('dev')
    hdr=dict(meta=metadata(),bs=BATCH,steps=STEPS,rate=RATE,rows=rows,table=table.tolist(),
             prefix=s.prefix,span=span.tolist())
    cache=Resume('factor_split_fit',dict(hdr,sha=checksum()),[])
    result=dict(hdr,identity=[],fits={})
    for offset in (0,1):
        suffix=Suffix(s,table,rows,offset,BATCH)
        result['identity'].append(suffix.diagnostics)
        for spec in SPECS:
            for seed in SEEDS:
                k=name(spec,seed,offset)
                print('start',k,time.ctime(),flush=True)
                v=cache(k,lambda:fit(suffix,span,spec,seed))
                result['fits'][k]=v
                loss=np.array(v['history'])[:,0]
                print(k,loss[:10].mean(),loss[-10:].mean(),torch.cuda.max_memory_allocated()/2**30,time.ctime(),flush=True)
        del suffix
    archive(DATA/'bases.json.gz',result)

if __name__=='__main__':
    main()
