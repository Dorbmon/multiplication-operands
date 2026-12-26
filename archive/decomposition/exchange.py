"""Two orthogonal rank-r exchanges in an unmodified frozen Qwen2.5 suffix.

Only the current query changes. Keys and values for all earlier positions are
indexed by recipient. Gradients flow through the model to the two bases only.
"""
from pathlib import Path
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F
from panel import cases, facts, terms
DIR=Path(__file__).resolve().parent
sys.path.insert(0,str(DIR.parent/'circuit'))
from engine import Model, Batch, metadata, archive
from channels import class_scores
DATA=DIR/'data'
SITES=range(16,25)
RANK=8
SEED=760
STEPS=192

class Prefix:
    """Read-only prefix with the current query appended on each forward."""
    def __init__(self,bank,idx):self.bank,self.idx=bank,idx
    def update(self,k,v,i,kw):
        ck,cv=self.bank[i]
        return torch.cat([ck.index_select(0,self.idx),k],2),torch.cat([cv.index_select(0,self.idx),v],2)

def onehot(n):return torch.tensor(n,device='cuda',dtype=torch.long)
def targets(table,idx,offset):
    ab,cd=idx.T
    t,k=onehot([terms(*f,offset) for f in table]).T
    return torch.stack([(t[cd]+k[ab])%10,(t[ab]+k[cd])%10,(t[cd]+k[cd])%10],1)

class Frozen:
    @torch.no_grad()
    def __init__(self):
        self.s=Model()
        self.s.m.requires_grad_(False).eval()
        self.rows=facts()
        batch=Batch(self.s,self.rows)
        self.clean=batch.run(steps=4)
        self.ok=class_scores(self.clean)==onehot([n*b for n,b in self.rows])
        # Replay first two steps in the same layout as ordinary decoding.
        # Capture the actual tens-query residual at every site. Supply the
        # mathematical hundreds digit even in the separate unfiltered check.
        batch.past.crop(batch.r)
        self.bank={}
        def keep(b,add):
            if b.i==0:return
            def save(i,x):self.bank[i]=x[:,0].float().clone()
            for i in SITES:
                if i<24:add(b.layers[i],lambda m,a,i=i:save(i,a[0]),pre=True)
                else:add(b.layers[-1],lambda m,a,h:save(24,h))
        hundred=onehot([[15+n*b//100]*2 for n,b in self.rows])
        self.prefix=batch.run(keep,steps=2,teacher=hundred)
        assert torch.equal(self.clean[self.ok,:2],self.prefix[self.ok])
        self.cache={i:(p.keys[:,:,:-1].clone(),p.values[:,:,:-1].clone())
                    for i,p in enumerate(batch.past.layers) if i>=16}
        self.pos=self.s.m.model.rotary_emb(self.bank[16].bfloat16(),onehot([[batch.r+2]]))
        idx=torch.arange(len(self.rows),device='cuda')
        for i in SITES:
            pred=self.logits(self.bank[i],idx,i,full=True)
            assert torch.equal(pred,self.prefix[:,1]),(i,int((pred!=self.prefix[:,1]).sum()))
        print('verified identity at every site',int(self.ok.sum()),len(self.rows),flush=True)

    def logits(self,residual,idx,site,full=False):
        x=residual.bfloat16().unsqueeze(1)
        past=Prefix(self.cache,idx)
        for i in range(site,24):
            x=self.s.layers[i](x,position_embeddings=self.pos,past_key_values=past)
        z=self.s.m.model.norm(x[:,0])
        if full:return self.s.m.lm_head(z).argmax(-1)
        return F.linear(z,self.s.m.lm_head.weight[15:25]).float()

    def swap(self,pairs,site,q,full=False):
        base,other=pairs.T
        x=self.bank[site][base]
        diff=self.bank[site][other]-x
        def expand(Q):return (diff@Q)@Q.T
        t,k=(expand(r) for r in q.chunk(2,dim=1))
        z=torch.stack([x+t,x+k,x+t+k],1)
        y=self.logits(z.flatten(0,1),base.repeat_interleave(3),site,full=full)
        return y.unflatten(0,(-1,3))

    @torch.no_grad()
    def predictions(self,pairs,site,q):
        return torch.cat([self.swap(p,site,q,full=True) for p in pairs.split(256)])

    @torch.no_grad()
    def entire(self,pairs,site):
        return torch.cat([self.logits(self.bank[site][p[:,1]],p[:,0],site,full=True) for p in pairs.split(768)])

def orthogonal(x):
    # Differentiable thin orthogonalization of 896 x 2r full-rank matrices.
    g=x.T@x
    L,info=torch.linalg.cholesky_ex(g)
    return torch.linalg.solve_triangular(L,x.T,upper=False).T.contiguous()

def fit(model,idx,site,offset=0,rank=RANK,seed=SEED,steps=STEPS):
    valid=model.ok[idx].all(1)
    y=targets(model.rows,idx,offset)[valid]
    pairs=idx[valid]
    generator=torch.Generator(device='cuda').manual_seed(seed)
    raw=torch.randn(896,rank*2,device='cuda',generator=generator)*896**-.5
    raw.requires_grad_(True)
    before=orthogonal(raw).detach()
    opt=torch.optim.Adam([raw],lr=.009)
    trace=[]
    with torch.enable_grad():
        for j in range(steps):
            opt.zero_grad(set_to_none=True)
            sel=torch.randint(len(pairs),(128,),generator=generator,device='cuda')
            scores=model.swap(pairs[sel],site,orthogonal(raw))
            loss=F.cross_entropy(scores.flatten(0,1),y[sel].flatten())
            if j%24==0 or j==steps-1:
                trace.append([j,float(loss.detach()),(scores.argmax(-1)==y[sel]).sum(0).tolist()])
            loss.backward()
            opt.step()
            if j==steps*3//4:opt.param_groups[0]['lr']*=.2
    after=orthogonal(raw.detach())
    assert torch.allclose(after.T@after,torch.eye(2*rank,device='cuda'),atol=5e-6)
    return before,after,trace

def pairs_by_set(axis):
    return {kind:onehot(cases(kind=='dev',axis)) for kind in ('dev','test')}

def show(name,pred,model,idx,offset):
    ok=model.ok[idx].all(1)
    ans=15+targets(model.rows,idx,offset)
    hits=((ans==pred)&ok[:,None]).sum(0)
    print(name,len(idx),int(ok.sum()),hits.tolist(),flush=True)
    return int(hits[:2].sum())

def result(model,idx):
    return dict(meta=metadata(),steps=STEPS,facts=model.rows,clean=model.clean.tolist(),
                prefix=model.prefix.tolist(),indices={k:v.tolist() for k,v in idx.items()},runs={})

def main(mode='full'):
    torch.set_float32_matmul_precision('highest')
    m=Frozen()
    idx=pairs_by_set('tens')
    out=result(m,idx)
    bases={}
    dev={}
    for s in ([18] if mode=='pilot' else SITES):
        runs=out['runs'][str(s)]={}
        for offset in ([0] if mode=='pilot' else [0,1]):
            print('Training',s,offset,time.ctime(),flush=True)
            before,q,trace=fit(m,idx['dev'],s,offset)
            print(trace[0],trace[-1])
            bases[f'{s}_{offset}']=q.detach().cpu().numpy()
            pred=m.predictions(idx['dev'],s,q)
            score=show('dev',pred,m,idx['dev'],offset)
            dev[s,offset]=score
            runs[str(offset)]=dict(trace=trace,dev=pred.tolist())
        if mode!='pilot':archive(DATA/'training.json.gz',out)
    if mode=='pilot':return
    out['selected']=[max(SITES,key=lambda s:dev[s,off]) for off in [0,1]]
    print('frozen choices',out['selected'],flush=True)
    np.savez_compressed(DATA/'bases.npz',**bases)
    for s in SITES:
        runs=out['runs'][str(s)]
        for off in [0,1]:
            pred=m.predictions(idx['test'],s,torch.from_numpy(bases[f'{s}_{off}']).cuda())
            show(('test',s,off),pred,m,idx['test'],off)
            runs[str(off)]['test']=pred.tolist()
        runs['random']=m.predictions(idx['test'],s,before).tolist()
        runs['full']=m.entire(idx['test'],s).tolist()
    archive(DATA/'exchange.json.gz',out)

if __name__=='__main__':main(*sys.argv[1:])
