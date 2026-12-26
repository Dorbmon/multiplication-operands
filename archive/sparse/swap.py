"""Select equal numbers of insertions and removals using checked discrete updates."""
import sys
import time,hashlib
import numpy as np
import torch
from sparsity import ROOT,DATA,BLOCKS,WIDTH,load,statistics,matrix,digest
from fit import Stored,collect,Weights,Model,Resume,metadata,archive
from fit_plan import BUDGETS,SEEDS,name

SIZE=256
ITERS=24
GROUP=64

def response(t,m):
    # A separate copy of the mask per example lets the estimator
    # average squared Jacobian products instead of squaring their sum.
    d=t.difference
    for j,l in enumerate(t.w.layers):
        if j==6:d=t.write(d)
        x=l.calc(t.prev[j]+d)-t.gated[j]
        d=d+(x*m[:,j,None,:])@l.v.T
    logits=t.logits(t.final+d)
    return logits-logits.mean(-1,keepdim=True)

def gradient(trace,mask,prng):
    n=trace.final.shape[0]
    z=mask[None].expand(n,-1,-1).detach().requires_grad_(True)
    pred=response(trace,z)
    loss=(pred-trace.target).square().mean()
    g,=torch.autograd.grad(loss,z,retain_graph=True)
    sign=torch.randint(2,pred.shape,device='cuda',generator=prng)*2-1
    jac,=torch.autograd.grad((pred*sign).sum(),z)
    return loss.detach(),g.sum(0),jac.square().sum(0)/pred.numel()

@torch.no_grad()
def objective(traces,mask):
    losses=[]
    for t in traces:
        v=response(t,mask[None])
        losses.append((v-t.target).square().mean())
    return torch.stack(losses).mean()

def verify(trace,init,seed):
    # Central finite difference where the mask is continuous. Use the
    # normalized gradient and independent random perturbations.
    rng=torch.Generator(device='cuda').manual_seed(seed)
    m=init*.5+.25
    base,g,_=gradient(trace,m,rng)
    out=[]
    for j in range(4):
        h=g/g.norm()if j==0 else (torch.randint(2,m.shape,device='cuda',generator=rng)*2-1).float()
        eps=.002
        a,b=(objective([trace],m+eps*i*h)for i in (-1,1))
        v=float((g*h).sum())
        r=float((b.double()-a.double())/(2*eps))
        out.append([v,r])
        assert np.isclose(r,v,rtol=.02,atol=.0015),(j,r,v)
    return out

def optimize(traces,initial,size,seed):
    rng=torch.Generator(device='cuda').manual_seed(seed+size)
    current=torch.as_tensor(matrix(initial,size//len(BLOCKS),True),device='cuda',dtype=torch.float32)
    def indices():return torch.where(current.flatten()>0)[0].tolist()
    original=indices()
    loss=[float(objective(traces,current))]
    steps=[]
    for j in range(ITERS):
        stats=[gradient(t,current,rng)for t in traces]
        base,g,h=(torch.stack(a).mean(0)for a in zip(*stats))
        assert abs(float(base)-loss[-1])<1e-4
        # For delta in {-1,+1}, the diagonal Gauss-Newton cost is
        # delta * grad(L) + ||J_i||^2 / number of scores.
        active=current.bool()
        n=size//4
        plus,ip=(g+h).masked_fill(active,torch.inf).flatten().topk(n,largest=False,sorted=True)
        minus,im=(h-g).masked_fill(~active,torch.inf).flatten().topk(n,largest=False,sorted=True)
        tests=[]
        limit=int(((plus+minus)<0).sum())
        while limit:
            trial=current.clone()
            trial.view(-1)[ip[:limit]]=1
            trial.view(-1)[im[:limit]]=0
            value=float(objective(traces,trial))
            tests.append([limit,value])
            if value<loss[-1]:
                current=trial
                break
            limit=max(1,limit//4)if limit>1 else 0
        loss.append(tests[-1][1] if limit else loss[-1])
        steps.append(tests)
    assert len(indices())==size and np.all(np.diff(loss)<=0)
    return dict(initial=original,indices=indices(),loss=loss,steps=steps)

def main():
    r=load('rank')
    init=statistics(r['parts'])['integral']
    s=Model()
    s.m.requires_grad_(False)
    w=Weights(s)
    pre,rope=collect(s,w,r)
    del s
    torch.cuda.empty_cache()
    def gpu(x):
        if isinstance(x,tuple):return tuple(gpu(v)for v in x)
        return x.to('cuda')
    store=Stored({k:gpu(v)for k,v in pre.items()},w)
    base=dict(meta=metadata(),seeds=SEEDS,budgets=BUDGETS,rows=r['rows'],bs=GROUP,n=SIZE,steps=ITERS)
    h=hashlib.sha256(digest().encode())
    for f in (ROOT/'swap.py',ROOT/'fit.py',ROOT/'fit_plan.py',DATA/'rank.json.gz'):h.update(f.read_bytes())
    save=Resume('sparse_swap',dict(base,sha=h.hexdigest()),[])
    out=dict(base,masks={},checks={},sample={})
    for seed in SEEDS:
        ix=np.random.default_rng(seed).choice(len(r['rows']),size=SIZE,replace=False)
        out['sample'][str(seed)]=ix.tolist()
        traces=[store.choose(k)for k in torch.as_tensor(ix,device='cuda').split(GROUP)]
        for t in traces:t.rope=rope
        x=torch.as_tensor(matrix(init,128,True),device='cuda',dtype=torch.float32)
        out['checks'][str(seed)]=verify(traces[0],x,seed)
        print(seed,out['checks'][str(seed)],flush=True)
        for budget in BUDGETS:
            k=name(budget,seed)
            z=save(k,lambda:optimize(traces,init,budget,seed))
            out['masks'][k]=z
            print(k,time.ctime(),z['loss'][0],z['loss'][-1],len(set(z['initial'])&set(z['indices'])),
                             torch.cuda.max_memory_allocated()/2**30,flush=True)
    archive(DATA/'swap.json.gz',out)
if __name__=='__main__':main()
