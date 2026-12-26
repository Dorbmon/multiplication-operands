"""Select jointly using the model's own centered digit scores as targets."""
import hashlib,json,time
import torch
import numpy as np
from sparsity import ROOT,DATA,BLOCKS,WIDTH,statistics,batches,rows,load,digest
from rank import Trace,Model,Weights,archive,metadata,codebook,Resume
from fit_plan import STEPS,SEEDS,BUDGETS,RATE,BATCH,name

def response(h,m):
    delta=h.difference
    for j,l in enumerate(h.w.layers):
        if j==6:delta=h.write(delta)
        difference=l.calc(h.prev[j]+delta)-h.gated[j]
        delta=delta+(difference*m[j])@l.v.T
    x=h.logits(h.final+delta)
    return x-x.mean(2,keepdim=True)

class Stored(Trace):
    def __init__(self,tape,w):
        self.tape=tape
        self.w=w
        for k,q in tape.items():setattr(self,k,q)
    def choose(self,idx):
        def take(z):
            if isinstance(z,tuple):return tuple(take(x)for x in z)
            return z[idx]
        return Stored({k:take(q)for k,q in self.tape.items()},self.w)

def collect(s,w,rank):
    @torch.no_grad()
    def part(group):
        trace=Trace(s,w,book,group)
        one=torch.ones(len(BLOCKS),WIDTH,device='cuda')
        x=trace.objective(one[None])[0]
        target=response(trace,one)
        assertion=target.gather(2,trace.goal[:,:,None]).sum((1,2))
        assert torch.allclose(x,assertion,atol=1e-4)
        assert np.allclose(x.tolist(),record['last'],atol=1e-4)
        t={k:getattr(trace,k) for k in ['e','q','odds','relative','final','difference']}
        t.update(prev=tuple(trace.prev),gated=tuple(trace.gated),target=target)
        return t,trace.rope
    book=codebook(s)
    parts=[]
    for (i,group),record in zip(batches('dev',rank['bs']),rank['parts'],strict=True):
        tape,r=part(group)
        def host(x):
            if isinstance(x,tuple):return tuple(host(v)for v in x)
            return x.cpu()
        parts.append({k:host(x)for k,x in tape.items()})
        if i==0:rope=r
        assert all(torch.equal(j,k) for j,k in zip(r,rope))
    def pack(a):
        if isinstance(a[0],tuple):return tuple(pack(t)for t in zip(*a))
        return torch.cat(a,dim=0)
    return {k:pack([g[k]for g in parts])for k in parts[0]},rope

def optimize(store,initial,size,seed):
    # A score produces an exact top-k bit vector on each forward pass.
    # Back propagation treats the selection as the identity (edge-popup).
    x=torch.as_tensor(initial,dtype=torch.float32,device='cuda')
    thresh=torch.topk(x.flatten(),size).values[-1]
    s=torch.nn.Parameter((.2*torch.log(x.clamp_min(1e-12)/thresh)).clamp(-3,3))
    loss_curve=[]
    rng=np.random.default_rng(seed)
    adam=torch.optim.Adam([s],lr=RATE,eps=1e-7)
    n=len(rows('dev'))
    idx=np.concatenate([rng.permutation(n)for _ in range((STEPS*BATCH+n-1)//n)])
    def hard():
        ids=torch.topk(s.detach().flatten(),size,sorted=False).indices
        y=torch.zeros_like(s)
        y.view(-1)[ids]=1
        return y
    def positions(x):
        return torch.where(x.flatten()>0)[0].tolist()
    origin=positions(hard())
    for j in range(STEPS):
        a=torch.as_tensor(idx[j*BATCH:(j+1)*BATCH],device='cuda')
        t=store.choose(a)
        t.rope=store.rope
        z=hard()+(s-s.detach())
        pred=response(t,z)
        loss=(pred-t.target).square().mean()
        adam.zero_grad(set_to_none=True)
        loss.backward()
        adam.step()
        loss_curve.append(loss.detach())
    loss=torch.stack(loss_curve).cpu().numpy()
    assert np.isfinite(loss).all()
    return dict(indices=positions(hard()),initial=origin,loss=loss.tolist())

def main():
    ref=load('rank')
    s=Model()
    s.m.requires_grad_(False)
    w=Weights(s)
    base,rope=collect(s,w,ref)
    del s
    torch.cuda.empty_cache()
    def to_gpu(x):
        if isinstance(x,tuple):return tuple(to_gpu(t)for t in x)
        return x.to('cuda')
    cached=Stored({k:to_gpu(v)for k,v in base.items()},w)
    cached.rope=rope
    init=statistics(ref['parts'])['integral']
    cfg=dict(meta=metadata(),steps=STEPS,bs=BATCH,rate=RATE,rows=ref['rows'],seeds=SEEDS,budgets=BUDGETS)
    paths=[DATA/'rank.json.gz',ROOT/'fit.py',ROOT/'fit_plan.py']
    source=hashlib.sha256(digest().encode())
    for p in paths:source.update(p.read_bytes())
    saved=Resume('sparse_fit',dict(cfg,sha=source.hexdigest()),[])
    result=dict(cfg,masks={})
    for size in BUDGETS:
        for seed in SEEDS:
            k=name(size,seed)
            fit=saved(k,lambda:optimize(cached,init,size,seed))
            result['masks'][k]=fit
            loss=fit['loss']
            print(k,time.ctime(),np.mean(loss[:10]),np.mean(loss[-10:]),
                   len(set(fit['indices'])&set(fit['initial'])),torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'fit.json.gz',result)
if __name__=='__main__':main()
